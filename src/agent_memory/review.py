"""`mem review`: the memories awaiting approval, and a human's approval or retirement of
one. Registered on the main app from cli.py."""

from __future__ import annotations

import json
import re
import sys
import unicodedata
import uuid
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Annotated, Any, Literal

import duckdb
import typer

from .capture.session import Observed
from .config import Config, ConfigError, command_config
from .db import AgentMemoryError, MemoryClient, sql_literal
from .lifecycle import HUMAN_AGENT, LifecyclePlan
from .mcp_server.tools import MemoryTools, ToolError
from .quarantine import is_invisible_or_bidi

if TYPE_CHECKING:
    from .judge.label_controller import Action, Screen
    from .judge.label_questions import Option

ReviewDecision = Literal["approve", "retire"]
ReviewStep = Literal["decision", "note", "summary"]

review_app = typer.Typer(
    help="The memories awaiting approval, and a human's approval or retirement of one.",
)

COMMAND = Observed("mem review", "record", "mem_cli_v1")
DONE = {"approve": "approved", "retire": "retired"}
DEFAULT_REASONS: dict[ReviewDecision, str] = {
    "approve": "approved in mem review",
    "retire": "retired in mem review",
}
REVIEW_INTRO = (
    "Approve lets a memory enter recall; retire withdraws it permanently.\n"
    "Press p for full provenance, ? for the review guide."
)
REVIEW_GUIDE = """Memory review guide

Approve vs. retire
Approve lets a waiting memory enter recall and accepts any pending correction
it carries (unless its predecessor was already replaced).
Retire withdraws the memory permanently; retirement cannot be undone.

Hidden characters and escaping
Invisible, bidirectional, tag, control, and surrogate characters are shown as
\\uXXXX or \\UXXXXXXXX escape sequences so nothing is hidden during review.
Escaping is for display only and does not alter what is stored in the ledger.

Replacements and stale predecessors
When a memory replaces an older memory, the older memory's ID and text are
shown below it. If the older memory was already replaced (stale_predecessor),
approving this memory will not activate it.

Audit reason
Each approve or retire action records an audit reason under the human agent.
Press Enter on Continue to use the default reason, or choose Add/edit custom
reason to write a one-line reason (blank clears back to the default).

Navigation
p  Open full provenance (metadata, creating session, review history, source events)
?  Open this guide
b  Go back to the previous step for this memory
r  Redo this memory from step 1 (from the summary screen)
s  Skip this memory; it stays waiting for approval
q  Quit this sitting; earlier saved decisions are already committed
"""

_MAX_METADATA_CHARS = 4_000
_MAX_EVENT_CHARS = 1_200
_MAX_PROVENANCE_CHARS = 64_000
_MAX_PROVENANCE_ACTIONS = 50
_MAX_PROVENANCE_EVENTS = 25
_MAX_REASON_PREVIEW_CHARS = 72
_STALE_PREDECESSOR_WARNING = (
    "Warning: the memory it corrects was already replaced, so approval will not activate it."
)


class ReviewError(AgentMemoryError):
    """`mem review` did not do what was asked."""


@dataclass(frozen=True)
class Waiting:
    """A memory whose standing an approval would change: one in quarantine, or an active one
    that a tool's output asked to put in another memory's place."""

    memory_id: str
    scope: str
    type: str
    trust_level: str
    content: str
    created_at: datetime
    written_by: str
    status: str
    pending_reason: str | None
    quarantined_by: str | None
    quarantine_reason: str | None
    # The memories an approval would supersede, each with its content.
    replaces: tuple[tuple[str, str], ...]

    @property
    def why(self) -> str:
        if self.status != "quarantined":
            return "a tool's output asked for it to replace another memory"
        if self.quarantined_by:
            reason = self.quarantine_reason or "no reason given"
            return f"{self.quarantined_by} quarantined it: {reason}"
        return "it came from a tool's output and was never approved"


def waiting(
    client: MemoryClient,
    *,
    scopes: list[str] | None = None,
    memory_id: str | None = None,
    limit: int | None = None,
) -> list[Waiting]:
    """The memories awaiting approval, oldest first. It is not a recall: none of it is something an
    agent may be shown, and nothing is recorded about the reading."""
    filters = ""
    if scopes:
        filters += f" AND m.scope IN ({', '.join(sql_literal(s) for s in scopes)})"
    if memory_id:
        filters += f" AND m.memory_id = {sql_literal(memory_id)}"
    if limit is not None:
        if limit < 1:
            return []
        limited = (
            "WITH target_memories AS ("
            "SELECT DISTINCT m.memory_id, m.created_at "
            "FROM memories m "
            "JOIN memory_status st ON st.memory_id = m.memory_id "
            "LEFT JOIN memory_proposal_status p ON p.successor_id = m.memory_id "
            "AND p.correction_status = 'pending' AND p.pending_reason = 'awaiting_approval' "
            f"WHERE (st.status = 'quarantined' OR p.proposal_id IS NOT NULL){filters} "
            f"ORDER BY m.created_at, m.memory_id LIMIT {limit}"
            ") "
        )
        source_join = "JOIN target_memories tm ON tm.memory_id = m.memory_id "
        where_clause = ""
    else:
        limited = ""
        source_join = ""
        where_clause = f"WHERE (st.status = 'quarantined' OR p.proposal_id IS NOT NULL){filters} "
    _, rows = client.query(
        f"{limited}"
        "SELECT m.memory_id::VARCHAR, m.scope, m.type, m.trust_level, m.content, m.created_at, "
        "coalesce(s.agent_id, 'unknown'), st.status, st.pending_reason, a.actor, a.reason, "
        "p.predecessor_id::VARCHAR, old.content "
        "FROM memories m "
        f"{source_join}"
        "JOIN memory_status st ON st.memory_id = m.memory_id "
        "JOIN memory_eligibility e ON e.memory_id = m.memory_id "
        "LEFT JOIN memory_actions a "
        "ON a.action_id = e.review_id AND e.last_review = 'quarantine' "
        "LEFT JOIN sessions s ON s.session_id = m.created_by_session "
        "LEFT JOIN memory_proposal_status p ON p.successor_id = m.memory_id "
        "AND p.correction_status = 'pending' AND p.pending_reason = 'awaiting_approval' "
        "LEFT JOIN memories old ON old.memory_id = p.predecessor_id "
        f"{where_clause}"
        "ORDER BY m.created_at, m.memory_id, p.predecessor_id"
    )
    found: dict[str, Waiting] = {}
    for *memory, predecessor, replaced in rows:
        current = found.setdefault(memory[0], Waiting(*memory, replaces=()))
        if predecessor and predecessor not in dict(current.replaces):
            found[memory[0]] = Waiting(
                *memory, replaces=(*current.replaces, (predecessor, replaced))
            )
    return list(found.values())


def _waiting_status(client: MemoryClient, memory_id: str) -> tuple[str, bool, str | None]:
    """Resolve canonical memory_id and return (target_id, is_waiting, current_status)."""
    target = LifecyclePlan(client).resolve(memory_id)
    tid = sql_literal(target)
    _, rows = client.query(
        "SELECT st.status, "
        "(st.status = 'quarantined' OR EXISTS ("
        "SELECT 1 FROM memory_proposal_status p "
        "WHERE p.successor_id = st.memory_id "
        "AND p.correction_status = 'pending' "
        "AND p.pending_reason = 'awaiting_approval'"
        ")) "
        f"FROM memory_status st WHERE st.memory_id = {tid}"
    )
    if not rows:
        return target, False, None
    current_status = str(rows[0][0]) if rows[0][0] is not None else None
    return target, bool(rows[0][1]), current_status


def reviewer(cfg: Config) -> MemoryTools:
    """What a human's review action is written with: the human agent, in a session of its own."""
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return MemoryTools(cfg, HUMAN_AGENT, harness_session_id=f"review-{stamp}", observed=COMMAND)


_PARTIAL_ESCAPE_RE = re.compile(r"\\(?:u[0-9a-f]{0,3}|U[0-9a-f]{0,7})?$")


def _escape_char(ch: str) -> str:
    cp = ord(ch)
    if 0x20 <= cp <= 0x7E or ch in "\n\t":
        return ch
    if ch == "\r" or unicodedata.category(ch) == "Cs" or is_invisible_or_bidi(ch):
        return f"\\u{cp:04x}" if cp <= 0xFFFF else f"\\U{cp:08x}"
    return ch


def _review_safe(value: str) -> str:
    """Render invisible, bidi, tag, control, and surrogate characters as explicit escapes.

    Display-only: never alters persisted ledger text.
    """
    return "".join(_escape_char(ch) for ch in value)


def _review_safe_bounded(value: str, limit: int) -> tuple[str, bool]:
    """Escape value for display, stopping cleanly before exceeding limit chars."""
    if limit <= 0:
        return "", bool(value)
    out: list[str] = []
    used = 0
    for ch in value:
        piece = _escape_char(ch)
        if used + len(piece) > limit:
            return "".join(out), True
        out.append(piece)
        used += len(piece)
    return "".join(out), False


def _truncate_rendered(text: str, limit: int, notice: str, *, force: bool = False) -> str:
    if not force and len(text) <= limit:
        return text
    budget = max(0, limit - len(notice))
    head = text[:budget]
    match = _PARTIAL_ESCAPE_RE.search(head)
    if match:
        head = head[: match.start()]
    return head + notice


def _single_line(value: str) -> str:
    return _review_safe(value).replace("\n", " ").replace("\t", " ")


def _indent(value: str, prefix: str = "  ") -> str:
    return "\n".join(f"{prefix}{line}" for line in value.splitlines())


def _bound_safe(value: str, limit: int, *, total_len: int | None = None) -> str:
    actual_len = len(value) if total_len is None else max(total_len, len(value))
    safe, truncated = _review_safe_bounded(value, limit)
    if truncated or actual_len > len(value):
        return f"{safe}\n... [truncated; {actual_len} chars total]"
    return safe


def _fmt_ts(value: Any) -> str:
    if isinstance(value, datetime):
        return value.astimezone().strftime("%Y-%m-%d %H:%M:%S %Z").strip()
    return _review_safe(str(value))


def _preview_reason(reason: str) -> str:
    flat = reason.replace("\n", " ").replace("\t", " ")
    safe, truncated = _review_safe_bounded(flat, _MAX_REASON_PREVIEW_CHARS)
    if not truncated:
        return safe
    short, _ = _review_safe_bounded(flat, _MAX_REASON_PREVIEW_CHARS - 1)
    return short + "…"


def _format_metadata(raw: str | None) -> str:
    if raw is None:
        return ""

    def _bounded_block(text: str) -> str:
        safe, truncated = _review_safe_bounded(text, _MAX_METADATA_CHARS)
        indented = _indent(safe)
        notice = (
            f"\n  ... [metadata truncated at {_MAX_METADATA_CHARS} chars; {len(text)} chars total]"
        )
        return _truncate_rendered(indented, _MAX_METADATA_CHARS, notice, force=truncated)

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return _bounded_block(raw)
    if parsed is None:
        return ""
    if not isinstance(parsed, dict):
        return _bounded_block(json.dumps(parsed, indent=2, ensure_ascii=False, sort_keys=True))

    lines: list[str] = []
    remaining = dict(parsed)

    graph = remaining.pop("graph", None)
    if isinstance(graph, dict):
        graph_extra = dict(graph)
        subj = graph_extra.pop("subject", None)
        pred = graph_extra.pop("predicate", None)
        obj = graph_extra.pop("object", None)
        if subj is not None or pred is not None or obj is not None:
            lines.append(
                f"  Graph triple: ({_review_safe(str(subj or ''))}) "
                f"--[{_review_safe(str(pred or ''))}]--> "
                f"({_review_safe(str(obj or ''))})"
            )
        subj_type = graph_extra.pop("subject_type", None)
        obj_type = graph_extra.pop("object_type", None)
        if subj_type or obj_type:
            lines.append(
                f"  Graph types: subject={_review_safe(str(subj_type or ''))}, "
                f"object={_review_safe(str(obj_type or ''))}"
            )
        aliases = graph_extra.pop("aliases", None)
        if isinstance(aliases, list) and aliases:
            shown = ", ".join(_review_safe(str(alias)) for alias in aliases)
            lines.append(f"  Graph aliases: {shown}")
        elif aliases is not None:
            graph_extra["aliases"] = aliases
        if graph_extra:
            remaining["graph"] = graph_extra
    elif graph is not None:
        remaining["graph"] = graph

    lesson = remaining.pop("lesson", None)
    if isinstance(lesson, dict):
        lesson_extra = dict(lesson)
        kind = lesson_extra.pop("kind", None)
        rule = lesson_extra.pop("rule", None)
        if kind:
            lines.append(f"  Lesson kind: {_review_safe(str(kind))}")
        if rule:
            lines.append(f"  Lesson rule: {_review_safe(str(rule))}")
        claims = lesson_extra.pop("claims", None)
        if isinstance(claims, list) and claims:
            lines.append("  Lesson claims:")
            for claim in claims:
                if isinstance(claim, dict):
                    claim_text = _review_safe(str(claim.get("text") or ""))
                    cited = claim.get("cited")
                    cite_str = (
                        " [" + ", ".join(_review_safe(str(c)) for c in cited) + "]"
                        if isinstance(cited, list) and cited
                        else ""
                    )
                    lines.append(f"    - {claim_text}{cite_str}")
                else:
                    lines.append(f"    - {_review_safe(str(claim))}")
        elif claims is not None:
            lesson_extra["claims"] = claims
        if lesson_extra:
            remaining["lesson"] = lesson_extra
    elif lesson is not None:
        remaining["lesson"] = lesson

    truncated_remaining = False
    remaining_total = 0
    if remaining:
        dumped = json.dumps(remaining, indent=2, ensure_ascii=False, sort_keys=True)
        remaining_total = len(dumped)
        used_so_far = sum(len(line) + 1 for line in lines)
        budget = max(0, _MAX_METADATA_CHARS - used_so_far)
        safe_dumped, truncated_remaining = _review_safe_bounded(dumped, budget)
        if safe_dumped:
            lines.append(_indent(safe_dumped))

    formatted = "\n".join(lines)
    if truncated_remaining or len(formatted) > _MAX_METADATA_CHARS:
        total_chars = max(len(formatted), remaining_total)
        notice = (
            f"\n  ... [metadata truncated at {_MAX_METADATA_CHARS} chars; "
            f"{total_chars} chars total]"
        )
        return _truncate_rendered(formatted, _MAX_METADATA_CHARS, notice, force=truncated_remaining)
    return formatted


def _format_content_screen(raw: str | None) -> list[str]:
    if raw is None:
        return []
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return []
    if not isinstance(parsed, dict):
        return []
    screen = parsed.get("content_screen")
    if not isinstance(screen, dict):
        return []
    lines: list[str] = []
    rules = screen.get("rules")
    if isinstance(rules, list) and rules:
        lines.append("  Screen rules: " + ", ".join(_review_safe(str(r)) for r in rules))
    findings = screen.get("findings")
    if isinstance(findings, list):
        for finding in findings:
            if not isinstance(finding, dict):
                continue
            rule = _review_safe(str(finding.get("rule") or ""))
            detail = _review_safe(str(finding.get("detail") or ""))
            field = finding.get("field")
            where = f" [{_review_safe(str(field))}]" if field else ""
            if rule or detail:
                lines.append(f"  Screen finding: {rule}{where}: {detail}")
    return lines


def _provenance_text(
    client: MemoryClient,
    memory: Waiting,
    *,
    session_cache: dict[str, tuple[Any, ...] | None] | None = None,
) -> str:
    """Read-only provenance view for a waiting memory. Writes no retrievals or events."""
    mid = sql_literal(memory.memory_id)
    _, mem_rows = client.query(
        "SELECT key, confidence, importance, valid_from, valid_to, expires_at, "
        "created_by_session::VARCHAR, supersedes::VARCHAR, metadata::JSON::VARCHAR "
        f"FROM memories WHERE memory_id = {mid}"
    )
    if mem_rows:
        (
            key,
            confidence,
            importance,
            valid_from,
            valid_to,
            expires_at,
            created_by_session,
            supersedes,
            metadata_json,
        ) = mem_rows[0]
    else:
        key = confidence = importance = valid_from = valid_to = expires_at = None
        created_by_session = supersedes = metadata_json = None

    sections: list[str] = []

    mem_lines = [
        "MEMORY",
        f"ID: {memory.memory_id}",
        f"Scope: {_review_safe(memory.scope)}",
        f"Type: {_review_safe(memory.type)}",
    ]
    if key is not None:
        mem_lines.append(f"Key: {_review_safe(str(key))}")
    mem_lines.append(f"Status: {_review_safe(memory.status)}")
    if memory.pending_reason is not None:
        mem_lines.append(f"Pending reason: {_review_safe(memory.pending_reason)}")
    mem_lines.append(f"Trust level: {_review_safe(memory.trust_level)}")
    if confidence is not None:
        mem_lines.append(f"Confidence: {confidence:g}")
    if importance is not None:
        mem_lines.append(f"Importance: {importance:g}")
    mem_lines.append(f"Created: {_fmt_ts(memory.created_at)}")
    mem_lines.append(f"Written by: {_review_safe(memory.written_by)}")
    if valid_from is not None:
        mem_lines.append(f"Valid from: {_fmt_ts(valid_from)}")
    if valid_to is not None:
        mem_lines.append(f"Valid to: {_fmt_ts(valid_to)}")
    if expires_at is not None:
        mem_lines.append(f"Expires at: {_fmt_ts(expires_at)}")
    if supersedes is not None:
        mem_lines.append(f"Supersedes: {supersedes}")
    mem_lines.append(f"Waits because: {_review_safe(memory.why)}")
    if memory.pending_reason == "stale_predecessor":
        mem_lines.append(_STALE_PREDECESSOR_WARNING)
    mem_lines.append("Content:")
    mem_lines.append(_indent(_review_safe(memory.content)))
    formatted_meta = _format_metadata(str(metadata_json) if metadata_json is not None else None)
    if formatted_meta:
        mem_lines.append("Metadata:")
        mem_lines.append(formatted_meta)
    sections.append("\n".join(mem_lines))

    if memory.replaces:
        rep_lines = ["REPLACES"]
        for pred_id, pred_content in memory.replaces:
            rep_lines.append(f"Predecessor: {pred_id}")
            rep_lines.append(_indent(_review_safe(pred_content)))
        sections.append("\n".join(rep_lines))

    if created_by_session is not None:
        sid = str(created_by_session)
        if session_cache is not None and sid in session_cache:
            sess_row = session_cache[sid]
        else:
            _, sess_rows = client.query(
                "SELECT agent_id, model, project, title, harness_session_id, "
                "harness_version, started_at "
                f"FROM session_summary WHERE session_id = {sql_literal(sid)}"
            )
            sess_row = tuple(sess_rows[0]) if sess_rows else None
            if session_cache is not None:
                session_cache[sid] = sess_row
        sess_lines = ["CREATING SESSION", f"Session ID: {sid}"]
        if sess_row is not None:
            agent_id, model, project, title, harness_sid, harness_ver, started_at = sess_row
            if agent_id is not None:
                sess_lines.append(f"Agent: {_review_safe(str(agent_id))}")
            if model is not None:
                sess_lines.append(f"Model: {_review_safe(str(model))}")
            if project is not None:
                sess_lines.append(f"Project: {_review_safe(str(project))}")
            if title is not None:
                sess_lines.append(f"Title: {_review_safe(str(title))}")
            if harness_sid is not None:
                sess_lines.append(f"Harness session: {_review_safe(str(harness_sid))}")
            if harness_ver is not None:
                sess_lines.append(f"Harness version: {_review_safe(str(harness_ver))}")
            if started_at is not None:
                sess_lines.append(f"Started: {_fmt_ts(started_at)}")
        else:
            sess_lines.append("(session summary not found)")
        sections.append("\n".join(sess_lines))

    _, action_rows = client.query(
        "SELECT action_id::VARCHAR, created_at, action, actor, "
        "related_memory_id::VARCHAR, reason, metadata::JSON::VARCHAR "
        f"FROM memory_actions WHERE memory_id = {mid} "
        "ORDER BY created_at, action_id "
        f"LIMIT {_MAX_PROVENANCE_ACTIONS + 1}"
    )
    act_lines = ["REVIEW HISTORY"]
    if not action_rows:
        act_lines.append("(no recorded review actions)")
    else:
        for row in action_rows[:_MAX_PROVENANCE_ACTIONS]:
            action_id, created_at, action_kind, actor, related_id, reason, act_meta = row
            act_lines.append(
                f"[{_fmt_ts(created_at)}] {_review_safe(str(action_kind))} "
                f"by {_review_safe(str(actor))} (action {action_id})"
            )
            if related_id is not None:
                act_lines.append(f"  Related memory: {related_id}")
            if reason is not None:
                act_lines.append(f"  Reason: {_review_safe(str(reason))}")
            act_lines.extend(
                _format_content_screen(str(act_meta) if act_meta is not None else None)
            )
        if len(action_rows) > _MAX_PROVENANCE_ACTIONS:
            act_lines.append(
                f"... (showing first {_MAX_PROVENANCE_ACTIONS} review actions; more exist)"
            )
    sections.append("\n".join(act_lines))

    _, event_rows = client.query(
        "SELECT ms.relation, e.event_id::VARCHAR, e.ts, e.kind, e.role, "
        f"left(e.content, {_MAX_EVENT_CHARS}), coalesce(length(e.content), 0), "
        "e.truncated, e.blob_ref "
        "FROM memory_sources ms "
        "JOIN events e ON e.event_id = ms.event_id "
        f"WHERE ms.memory_id = {mid} "
        "ORDER BY e.ts, e.recorded_at, e.event_id "
        f"LIMIT {_MAX_PROVENANCE_EVENTS + 1}"
    )
    ev_lines = ["SOURCE EVENTS"]
    if not event_rows:
        ev_lines.append("(no linked source events)")
    else:
        for row in event_rows[:_MAX_PROVENANCE_EVENTS]:
            relation, event_id, ts, kind, role, content, content_len, truncated, blob_ref = row
            role_part = f" ({_review_safe(str(role))})" if role else ""
            ev_lines.append(
                f"[{_fmt_ts(ts)}] {_review_safe(str(relation))} · "
                f"{_review_safe(str(kind))}{role_part} · event {event_id}"
            )
            notes: list[str] = []
            if truncated:
                notes.append("truncated")
            if blob_ref:
                notes.append(f"blob: {_review_safe(str(blob_ref))}")
            if notes:
                ev_lines.append(f"  ({'; '.join(notes)})")
            if content:
                ev_lines.append(
                    _indent(
                        _bound_safe(
                            str(content),
                            _MAX_EVENT_CHARS,
                            total_len=int(content_len or 0),
                        )
                    )
                )
        if len(event_rows) > _MAX_PROVENANCE_EVENTS:
            ev_lines.append(
                f"... (showing first {_MAX_PROVENANCE_EVENTS} source events; more exist)"
            )
    sections.append("\n".join(ev_lines))

    rendered = "\n\n".join(sections)
    notice = (
        f"\n\n... [provenance truncated at {_MAX_PROVENANCE_CHARS} chars; "
        f"{len(rendered)} chars total]"
    )
    return _truncate_rendered(rendered, _MAX_PROVENANCE_CHARS, notice)


def _memory_card(memory: Waiting) -> str:
    lines = [
        f"Memory: {memory.memory_id}",
        f"Status: {_review_safe(memory.status)}",
        f"Waits because: {_review_safe(memory.why)}",
        "",
        _review_safe(memory.content),
    ]
    for pred_id, pred_content in memory.replaces:
        lines.append("")
        lines.append(f"Approving replaces {pred_id}:")
        lines.append(_indent(_review_safe(pred_content)))
    if memory.pending_reason == "stale_predecessor":
        lines.append("")
        lines.append(_STALE_PREDECESSOR_WARNING)
    return "\n".join(lines)


def _format_decision_outcome(action: str, result: Mapping[str, Any]) -> str:
    pending = f" ({result['pending_reason']})" if result["pending_reason"] else ""
    return f"{DONE[action]} {result['resolved_memory_id']}: now {result['status']}{pending}"


class MemoryReviewController:
    """Interactive triage controller for memories awaiting human approval."""

    _STEPS: tuple[ReviewStep, ...] = ("decision", "note", "summary")

    def __init__(
        self,
        cfg: Config,
        items: Sequence[Waiting],
        *,
        tools_factory: Callable[[Config], MemoryTools] = reviewer,
    ) -> None:
        self.cfg = cfg
        self.todo = list(items)
        self.index = 0
        self.approved = 0
        self.retired = 0
        self.skipped = 0
        self.already_resolved = 0
        self.queued = 0
        self.stopped = False
        self.position = 0
        self.decision: ReviewDecision | Literal[""] = ""
        self.custom_reason = ""
        self.notice = REVIEW_INTRO
        self._tools_factory = tools_factory
        self._tools: MemoryTools | None = None
        self._session_cache: dict[str, tuple[Any, ...] | None] = {}
        self._item_provenance: str | None = None
        self._item_metadata: str | None = None
        self._item_card: str | None = None

    @property
    def done(self) -> bool:
        return self.stopped or self.index >= len(self.todo)

    @property
    def step(self) -> ReviewStep:
        return self._STEPS[self.position]

    @property
    def effective_reason(self) -> str:
        if self.custom_reason:
            return self.custom_reason
        return DEFAULT_REASONS[self.decision] if self.decision else ""

    def _reset_tools_client(self) -> None:
        if self._tools is not None:
            with suppress(duckdb.Error):
                self._tools.close()

    def _load_provenance(self, memory: Waiting) -> str:
        if self._item_provenance is not None:
            return self._item_provenance
        try:
            # Open a fresh short-lived client rather than caching one across human idle time:
            # Quack keep-alive sockets can outlive quack_stop instead of reporting disconnect.
            with MemoryClient.from_config(self.cfg) as client:
                loaded = _provenance_text(client, memory, session_cache=self._session_cache)
        except (AgentMemoryError, ConfigError, duckdb.Error):
            return "Provenance unavailable (could not reach mem serve)."
        self._item_provenance = loaded
        return loaded

    def _metadata(self, memory: Waiting) -> str:
        if self._item_metadata is None:
            when = memory.created_at.astimezone().strftime("%Y-%m-%d %H:%M")
            self._item_metadata = _single_line(
                f"Scope: {memory.scope} · Type: {memory.type} · Trust: {memory.trust_level} · "
                f"By: {memory.written_by} · {when}"
            )
        return self._item_metadata

    def _card(self, memory: Waiting) -> str:
        if self._item_card is None:
            self._item_card = _memory_card(memory)
        return self._item_card

    def _build_screen(
        self,
        memory: Waiting,
        *,
        subject: str,
        step_key: str,
        evidence: str,
        question: str,
        options: list[Option],
        selected: str,
        can_back: bool,
        can_redo: bool = False,
        note: str = "",
    ) -> Screen:
        from .judge.label_controller import Screen
        from .judge.label_questions import REVIEW_KEY_PREFIX

        return Screen(
            item=self.index + 1,
            total=len(self.todo),
            subject=subject,
            key=f"{REVIEW_KEY_PREFIX}{self.index + 1}:{step_key}",
            metadata=self._metadata(memory),
            evidence=evidence,
            projection=self._load_provenance(memory),
            question=question,
            options=options,
            selected=selected,
            note=note,
            can_back=can_back,
            can_redo=can_redo,
            notice=self.notice,
            guide=REVIEW_GUIDE,
            drafts=[],
        )

    def screen(self) -> Screen:
        from .judge.label_questions import Option, display_safe

        if self.done:
            raise ReviewError("this sitting has ended")
        memory = self.todo[self.index]
        step = self.step

        if step == "decision":
            return self._build_screen(
                memory,
                subject="Memory",
                step_key="decision",
                evidence=self._card(memory),
                question="What should happen to this memory?",
                options=[
                    Option("approve", "Approve for recall"),
                    Option("retire", "Retire permanently"),
                ],
                selected=self.decision or "approve",
                can_back=False,
            )

        effective = self.effective_reason
        if step == "note":
            decision_label = (
                "Approve for recall" if self.decision == "approve" else "Retire permanently"
            )
            preview = _preview_reason(effective)
            return self._build_screen(
                memory,
                subject="Reason",
                step_key="note",
                evidence=f"Decision: {decision_label}\n\n{self._card(memory)}",
                question="Add a custom audit reason?",
                options=[
                    Option("continue", f"Continue (reason: {preview})"),
                    Option("edit", "Add/edit custom reason"),
                ],
                selected="continue",
                note=display_safe(self.custom_reason),
                can_back=True,
            )

        action_label = (
            "Approve for recall"
            if self.decision == "approve"
            else "Retire permanently (cannot be undone)"
        )
        default_tag = " (default)" if not self.custom_reason else ""
        summary_lines = [
            f"Action: {action_label}",
            f"Memory: {memory.memory_id}",
            f"Reason: {_review_safe(effective)}{default_tag}",
        ]
        for pred_id, pred_content in memory.replaces:
            summary_lines.append("")
            heading = (
                f"Approving replaces {pred_id}:"
                if self.decision == "approve"
                else f"Proposed replacement for {pred_id} (kept unchanged on retire):"
            )
            summary_lines.append(heading)
            summary_lines.append(_indent(_review_safe(pred_content)))
        if self.decision == "approve" and memory.pending_reason == "stale_predecessor":
            summary_lines.append("")
            summary_lines.append(_STALE_PREDECESSOR_WARNING)
        summary_lines.extend(["", _review_safe(memory.content)])
        return self._build_screen(
            memory,
            subject="Summary",
            step_key="summary",
            evidence="\n".join(summary_lines),
            question="Confirm this review decision?",
            options=[
                Option(
                    "save",
                    "Approve memory" if self.decision == "approve" else "Retire memory",
                ),
                Option("redo", "Redo item"),
            ],
            selected="save",
            can_back=True,
            can_redo=True,
        )

    def apply(self, action: Action) -> None:
        if self.done:
            raise ReviewError("action after review ended")
        if action.action not in ("answer", "note") and action.value:
            raise ReviewError("navigation action must not contain a value")
        step = self.step
        can_back = self.position > 0
        can_redo = step == "summary"
        self.notice = ""
        if action.action == "quit":
            self.stopped = True
        elif action.action == "skip":
            self.skipped += 1
            self.notice = "Skipped. This memory still awaits approval."
            self._advance()
        elif action.action == "back" and can_back:
            self.position -= 1
        elif action.action == "redo" and can_redo:
            self._redo()
        elif action.action == "note" and step == "note":
            from .judge.label_questions import is_valid_note_line

            if not is_valid_note_line(action.value):
                raise ReviewError("reason must be one line of plain text, at most 4096 bytes")
            self.custom_reason = action.value.strip()
        elif action.action == "answer":
            if step == "decision" and action.value in ("approve", "retire"):
                self.decision = "approve" if action.value == "approve" else "retire"
                self.position = 1
            elif step == "note" and action.value in ("continue", "edit"):
                if action.value != "continue":
                    raise ReviewError("edit reason through the reason input")
                self.position = 2
            elif step == "summary" and action.value in ("save", "redo"):
                if action.value == "save":
                    self._save()
                else:
                    self._redo()
            else:
                raise ReviewError("action is not available on this screen")
        else:
            raise ReviewError("action is not available on this screen")

    def _advance(self) -> None:
        self.index += 1
        self.position = 0
        self.decision = ""
        self.custom_reason = ""
        self._item_provenance = None
        self._item_metadata = None
        self._item_card = None

    def _redo(self) -> None:
        self.position = 0
        self.notice = "Review your decision, then confirm."

    def _save(self) -> None:
        memory = self.todo[self.index]
        decision = self.decision
        if not decision:
            raise ReviewError("no review decision selected")
        try:
            # Fresh client verifies mem serve is accepting connections before
            # self._tools.review(), avoiding spurious spooling while keeping one human session.
            with MemoryClient.from_config(self.cfg) as client:
                target, still_waiting, current_status = _waiting_status(client, memory.memory_id)
        except (AgentMemoryError, ConfigError, duckdb.Error):
            self._reset_tools_client()
            self.notice = (
                "Could not reach mem serve. Start it and retry, or quit. "
                "Earlier saved decisions are safe."
            )
            return

        if not still_waiting:
            self.already_resolved += 1
            self.notice = (
                f"Already {current_status or 'missing'}: {target} was resolved in another session."
            )
            self._advance()
            return

        if self._tools is None:
            self._tools = self._tools_factory(self.cfg)
        try:
            result: dict[str, Any] = self._tools.review(decision, target, self.effective_reason)
        except ToolError as exc:
            self.notice = f"Could not save decision: {exc}"
            return

        if result["queued"]:
            self.queued += 1
            self.notice = (
                f"Server disconnected during write: {DONE[decision]} {target} "
                "queued to spool (`mem ingest --spool`)."
            )
            self._advance()
            return

        if decision == "approve":
            self.approved += 1
        else:
            self.retired += 1
        outcome = _format_decision_outcome(decision, result)
        self.notice = outcome[0].upper() + outcome[1:] + "."
        self._advance()

    def close(self) -> None:
        self._reset_tools_client()
        self._tools = None

    def result_text(self) -> str:
        prefix = "Stopped. " if self.stopped else ""
        parts = [
            f"Approved {self.approved}",
            f"retired {self.retired}",
            f"skipped {self.skipped}",
        ]
        if self.already_resolved:
            parts.append(f"already resolved {self.already_resolved}")
        if self.queued:
            parts.append(f"queued {self.queued}")
        remaining = max(0, len(self.todo) - self.index)
        if self.stopped and remaining:
            parts.append(f"{remaining} remaining")
        return prefix + ", ".join(parts) + "."


def _memory_id(value: str) -> str:
    try:
        return str(uuid.UUID(value))
    except ValueError:
        raise typer.BadParameter("give the memory's id, as `mem review list` prints it") from None


def _reason(value: str) -> str:
    if not value.strip():
        raise typer.BadParameter("say why")
    return value


SCOPES = Annotated[
    list[str] | None,
    typer.Option("--scope", help="Scope to read; repeatable. Default: every scope."),
]
MEMORY_ID = Annotated[str, typer.Argument(callback=_memory_id, help="The memory's id.")]
REASON = Annotated[
    str, typer.Option(callback=_reason, help="Why. It is kept with the review action, redacted.")
]


def _show(memory: Waiting) -> None:
    when = memory.created_at.astimezone().strftime("%Y-%m-%d %H:%M")
    print(memory.memory_id)
    print(
        f"  {memory.type} in scope {memory.scope}, {memory.trust_level} trust, "
        f"written by {memory.written_by} on {when}"
    )
    print(f"  waits because {memory.why}")
    _quote(memory.content)
    for predecessor, content in memory.replaces:
        print(f"  approving it replaces {predecessor}:")
        _quote(content)
    if memory.pending_reason == "stale_predecessor":
        print("  the memory it corrects was already replaced, so approval will not activate it")


def _quote(content: str) -> None:
    for line in content.splitlines():
        print(f"    {line}")


def _decide(cfg: Config, action: str, memory_id: str, reason: str) -> None:
    tools = reviewer(cfg)
    try:
        result: dict[str, Any] = tools.review(action, memory_id, reason)
    finally:
        tools.close()
    if result["queued"]:
        print(
            f"the server did not answer: {DONE[action]} {memory_id} once the spool is replayed "
            "(`mem ingest --spool`)"
        )
        return
    print(_format_decision_outcome(action, result))


@review_app.callback(invoke_without_command=True)
def review_interactive(
    ctx: typer.Context,
    scope: SCOPES = None,
    limit: Annotated[
        int | None,
        typer.Option(min=1, help="Maximum waiting memories to review in this sitting."),
    ] = None,
    plain: Annotated[
        bool,
        typer.Option("--plain", help="Use numbered prompts instead of the terminal UI."),
    ] = False,
) -> None:
    """Interactively approve or retire memories awaiting approval, oldest first."""
    if ctx.invoked_subcommand is not None:
        if scope or limit is not None or plain:
            raise typer.BadParameter(
                f"place options after `{ctx.invoked_subcommand}` or omit the subcommand for "
                "interactive review"
            )
        return
    if not sys.stdin.isatty():
        raise ReviewError(
            "reviewing memories interactively takes a human at a terminal; "
            "run `mem review` yourself or use `mem review list`"
        )
    cfg = command_config(ctx)
    with MemoryClient.from_config(cfg) as client:
        found = waiting(client, scopes=scope, limit=limit)
    if not found:
        print("nothing awaits approval")
        return
    controller = MemoryReviewController(cfg, found)
    try:
        from .judge.label_frontend import drive

        drive(controller, plain=plain, progress=lambda msg: typer.echo(msg, err=True))
    finally:
        controller.close()
    print(controller.result_text())


@review_app.command("list")
def list_waiting(ctx: typer.Context, scope: SCOPES = None) -> None:
    """Every memory awaiting approval, oldest first: those in quarantine, and active ones a
    tool's output asked to put in another memory's place."""
    with MemoryClient.from_config(command_config(ctx)) as client:
        found = waiting(client, scopes=scope)
    if not found:
        print("nothing awaits approval")
        return
    for memory in found:
        _show(memory)
        print()
    count = len(found)
    print(f"{count} {'memory awaits' if count == 1 else 'memories await'} approval")


@review_app.command()
def approve(ctx: typer.Context, memory_id: MEMORY_ID, reason: REASON) -> None:
    """Let a memory awaiting approval be recalled. It shows the memory and asks for a yes
    typed at a terminal: an approval is a human's, so a yes that is piped in is refused."""
    if not sys.stdin.isatty():
        raise ReviewError(
            "approving a memory takes a human at a terminal; run `mem review approve` yourself"
        )
    cfg = command_config(ctx)
    with MemoryClient.from_config(cfg) as client:
        # A duplicate's id stands for its canonical, as it does in every review action.
        target = LifecyclePlan(client).resolve(memory_id)
        found = waiting(client, memory_id=target)
        if not found:
            _, rows = client.query(
                f"SELECT status FROM memory_status WHERE memory_id = {sql_literal(target)}"
            )
            raise ReviewError(
                f"memory {target} is {rows[0][0]}; there is nothing to approve"
                if rows
                else f"no memory {target}"
            )
    _show(found[0])
    print("Approve this memory? [y/N] ", end="", flush=True)
    if sys.stdin.readline().strip().lower() not in ("y", "yes"):
        raise ReviewError("not approved")
    _decide(cfg, "approve", target, reason)


@review_app.command()
def retire(ctx: typer.Context, memory_id: MEMORY_ID, reason: REASON) -> None:
    """Withdraw a memory for good, whether or not it awaits approval. Retirement is not undone."""
    _decide(command_config(ctx), "retire", memory_id, reason)
