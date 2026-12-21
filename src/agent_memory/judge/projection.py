"""The projection (`projection_v3`): the bounded, deterministic text a judge sees for a turn.

Built from ledger events only. Event ids never enter the text; a sidecar maps the numbered
lines back to events so a verdict can cite evidence without the text leaving the machine.
User messages are shown without the harness blocks the transcript wraps them in, and the
header says who started the session, how the turn closed, and who wrote the next message.

The drafter sees the same text without the NEXT MESSAGE entry (`drafter_rendering`), so a
lesson cannot fuse the request with an unrelated follow-up. The sidecar is shared, so cited
line numbers mean the same thing in both renderings.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..capture.redact import Redactor
from ..db import MemoryClient, sql_literal
from .provenance import strip_harness_blocks
from .triggers import Candidate, parse_payload, read_blob

PROJECTION_VERSION = "projection_v3"

PROVENANCE_LABEL = {"human": "human", "parent_agent": "parent agent", "harness": "harness"}

USER_CHARS = 1500
ASSISTANT_CHARS = 1500
TOOL_INPUT_CHARS = 200
ERROR_RESULT_CHARS = 300
OK_RESULT_CHARS = 120
NEXT_USER_CHARS = 1000
MAX_TOOL_CALLS = 12
MAX_CHARS = 24_000

PROJECTION_BOUNDS: dict[str, int] = {
    "user_chars": USER_CHARS,
    "assistant_chars": ASSISTANT_CHARS,
    "tool_input_chars": TOOL_INPUT_CHARS,
    "ok_result_chars": OK_RESULT_CHARS,
    "err_result_chars": ERROR_RESULT_CHARS,
    "max_tool_calls": MAX_TOOL_CALLS,
    "total_chars": MAX_CHARS,
    "next_user_chars": NEXT_USER_CHARS,
}

CONTENT_SQL = (
    "SELECT event_id::VARCHAR, kind, content, CAST(payload AS JSON)::VARCHAR, "
    "parent_event_id::VARCHAR, ts::VARCHAR, seq, truncated, blob_ref "
    "FROM events WHERE event_id IN ({ids}) ORDER BY ts, seq, recorded_at"
)


@dataclass(frozen=True)
class FullEvent:
    event_id: str
    kind: str
    content: str
    payload: dict[str, Any] | None
    parent_event_id: str | None


@dataclass
class Projection:
    text: str
    sidecar: list[dict[str, Any]] = field(default_factory=list)
    redactions: int = 0

    @property
    def hash(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ProjectionClipping:
    """Read-only record of which projection bounds clipped one turn."""

    user_chars: bool = False
    assistant_chars: bool = False
    tool_input_chars: bool = False
    ok_result_chars: bool = False
    err_result_chars: bool = False
    max_tool_calls: bool = False
    total_chars: bool = False
    next_user_chars: bool = False
    tool_calls_total: int = 0
    tool_calls_omitted: int = 0
    tool_inputs_clipped: int = 0
    ok_results_clipped: int = 0
    err_results_clipped: int = 0
    raw_projection_chars: int = 0

    @property
    def any_clipped(self) -> bool:
        return (
            self.user_chars
            or self.assistant_chars
            or self.tool_input_chars
            or self.ok_result_chars
            or self.err_result_chars
            or self.max_tool_calls
            or self.total_chars
            or self.next_user_chars
        )

    @property
    def drafter_clipped(self) -> bool:
        return (
            self.user_chars
            or self.assistant_chars
            or self.tool_input_chars
            or self.ok_result_chars
            or self.err_result_chars
            or self.max_tool_calls
            or self.total_chars
        )

    def bound_flags(self) -> dict[str, bool]:
        return {
            "user_chars": self.user_chars,
            "assistant_chars": self.assistant_chars,
            "tool_input_chars": self.tool_input_chars,
            "ok_result_chars": self.ok_result_chars,
            "err_result_chars": self.err_result_chars,
            "max_tool_calls": self.max_tool_calls,
            "total_chars": self.total_chars,
            "next_user_chars": self.next_user_chars,
        }


_NEXT_MESSAGE = re.compile(r"\n\[\d+\] NEXT MESSAGE\b")


def drafter_rendering(text: str) -> str:
    """The projection without its NEXT MESSAGE entry. That entry is always the last one, so
    everything from its marker on is dropped; the numbering of the rest is unchanged."""
    matches = list(_NEXT_MESSAGE.finditer(text))
    return text[: matches[-1].start()] if matches else text


def fetch_events(
    client: MemoryClient, event_ids: Sequence[str], blob_dir: Path | None = None
) -> list[FullEvent]:
    """Events by id. A user message truncated inline is completed from its blob, because the
    request often sits after the harness blocks the 4 KiB cut lands in. Tool text stays inline;
    it is clipped far shorter anyway."""
    if not event_ids:
        return []
    ids = ", ".join(sql_literal(e) for e in event_ids)
    _, rows = client.query(CONTENT_SQL.format(ids=ids))
    out = []
    for eid, kind, content, payload, parent, _ts, _seq, truncated, blob_ref in rows:
        text = content or ""
        if kind == "user_msg" and truncated and blob_ref and blob_dir is not None:
            text = read_blob(blob_dir, str(blob_ref)) or text
        out.append(FullEvent(str(eid), str(kind), text, parse_payload(payload), parent or None))
    return out


def _clip_with_flag(text: str, limit: int) -> tuple[str, bool]:
    text = text.strip()
    if len(text) <= limit:
        return text, False
    return text[: limit - 1].rstrip() + "…", True


def _clip(text: str, limit: int) -> str:
    clipped, _ = _clip_with_flag(text, limit)
    return clipped


def _one_line_with_flag(text: str, limit: int) -> tuple[str, bool]:
    return _clip_with_flag(" ".join(text.split()), limit)


def _one_line(text: str, limit: int) -> str:
    clipped, _ = _one_line_with_flag(text, limit)
    return clipped


def _user_text_with_flag(
    content: str, limit: int, *, agent_id: str | None = None
) -> tuple[str, bool]:
    body, removed = strip_harness_blocks(content, agent_id=agent_id)
    note = f" [{removed} harness block(s) removed]" if removed else ""
    if not body:
        return "(harness only)" + note, False
    clipped, did_clip = _clip_with_flag(body, limit)
    return clipped + note, did_clip


def _user_text(content: str, limit: int, *, agent_id: str | None = None) -> str:
    text, _ = _user_text_with_flag(content, limit, agent_id=agent_id)
    return text


def _build_projection(
    candidate: Candidate,
    events: Sequence[FullEvent],
    next_user: FullEvent | None,
    redactor: Redactor | None = None,
) -> tuple[Projection, ProjectionClipping]:
    by_id = {e.event_id: e for e in events}
    ordered = [by_id[eid] for eid in candidate.event_ids if eid in by_id]
    calls = [e for e in ordered if e.kind == "tool_call"]
    results_by_call: dict[str, FullEvent] = {}
    for e in ordered:
        if e.kind == "tool_result" and e.parent_event_id:
            results_by_call.setdefault(e.parent_event_id, e)
    user = next((e for e in ordered if e.kind == "user_msg"), None)
    assistant_texts = [e for e in ordered if e.kind == "assistant_msg" and e.content.strip()]
    final_assistant = assistant_texts[-1] if assistant_texts else None

    lines: list[str] = []
    sidecar: list[dict[str, Any]] = []
    counter = 0

    def add(text: str, event: FullEvent | None, kind: str) -> None:
        nonlocal counter
        counter += 1
        lines.append(f"[{counter}] {text}")
        sidecar.append({"n": counter, "event_id": event.event_id if event else None, "kind": kind})

    user_clipped = False
    assistant_clipped = False
    next_user_clipped = False
    tool_inputs_clipped = 0
    ok_results_clipped = 0
    err_results_clipped = 0

    caller = f"agent:{candidate.caller_role}" if candidate.caller_role else candidate.caller
    header = (
        f"Coding-agent turn. project={candidate.project or 'unknown'} "
        f"session_started_by={caller} closed_by={candidate.closed_by} "
        f"outcome={candidate.outcome_reason or 'none'} "
        f"tool_calls={len(calls)} tool_errors={candidate.facts.get('tool_error_count', 0)}"
    )
    lines.append(header)
    if user is not None:
        who = "REQUEST (parent agent)" if candidate.caller != "human" else "REQUEST (human)"
        rendered_user, user_clipped = _user_text_with_flag(
            user.content, USER_CHARS, agent_id=candidate.agent_id
        )
        add(f"{who}: " + rendered_user, user, "user_msg")

    shown = calls
    omitted = 0
    if len(calls) > MAX_TOOL_CALLS:
        half = MAX_TOOL_CALLS // 2
        shown = calls[:half] + calls[-half:]
        omitted = len(calls) - len(shown)
    for index, call in enumerate(shown):
        if omitted and index == MAX_TOOL_CALLS // 2:
            lines.append(f"... {omitted} tool call(s) omitted ...")
        name = str((call.payload or {}).get("tool_name") or "tool")
        tool_input = (call.payload or {}).get("tool_input")
        rendered = (
            json.dumps(tool_input, ensure_ascii=False, sort_keys=True, default=str)
            if tool_input is not None
            else call.content
        )
        rendered_input, clipped_input = _one_line_with_flag(rendered, TOOL_INPUT_CHARS)
        if clipped_input:
            tool_inputs_clipped += 1
        add(f"TOOL CALL {name}: {rendered_input}", call, "tool_call")
        result = results_by_call.get(call.event_id)
        if result is None:
            continue
        is_error = bool((result.payload or {}).get("is_error"))
        if is_error:
            rendered_err, clipped_err = _one_line_with_flag(result.content, ERROR_RESULT_CHARS)
            if clipped_err:
                err_results_clipped += 1
            add(
                "TOOL RESULT (error): " + rendered_err,
                result,
                "tool_result",
            )
        else:
            rendered_ok, clipped_ok = _one_line_with_flag(result.content, OK_RESULT_CHARS)
            if clipped_ok:
                ok_results_clipped += 1
            add(
                "TOOL RESULT (ok): " + rendered_ok,
                result,
                "tool_result",
            )
    if final_assistant is not None:
        rendered_assistant, assistant_clipped = _clip_with_flag(
            final_assistant.content, ASSISTANT_CHARS
        )
        add(
            "ASSISTANT (final): " + rendered_assistant,
            final_assistant,
            "assistant_msg",
        )
    add(f"OUTCOME: {candidate.outcome_reason or 'none recorded'}", None, "outcome")
    if next_user is not None:
        who = PROVENANCE_LABEL.get(candidate.next_provenance or "", "unknown")
        rendered_next, next_user_clipped = _user_text_with_flag(
            next_user.content, NEXT_USER_CHARS, agent_id=candidate.agent_id
        )
        add(
            f"NEXT MESSAGE ({who}): " + rendered_next,
            next_user,
            "user_msg",
        )
    else:
        add("NEXT MESSAGE: (none; last request of the session)", None, "user_msg")

    text = "\n".join(lines)
    raw_chars = len(text)
    total_clipped = raw_chars > MAX_CHARS
    if total_clipped:
        text = text[: MAX_CHARS - 20].rstrip() + "\n... [projection cut]"
    redactions = 0
    if redactor is not None:
        text, redactions = redactor.text(text)
    clipping = ProjectionClipping(
        user_chars=user_clipped,
        assistant_chars=assistant_clipped,
        tool_input_chars=tool_inputs_clipped > 0,
        ok_result_chars=ok_results_clipped > 0,
        err_result_chars=err_results_clipped > 0,
        max_tool_calls=omitted > 0,
        total_chars=total_clipped,
        next_user_chars=next_user_clipped,
        tool_calls_total=len(calls),
        tool_calls_omitted=omitted,
        tool_inputs_clipped=tool_inputs_clipped,
        ok_results_clipped=ok_results_clipped,
        err_results_clipped=err_results_clipped,
        raw_projection_chars=raw_chars,
    )
    return Projection(text=text, sidecar=sidecar, redactions=redactions), clipping


def build_projection(
    candidate: Candidate,
    events: Sequence[FullEvent],
    next_user: FullEvent | None,
    redactor: Redactor | None = None,
) -> Projection:
    projection, _ = _build_projection(candidate, events, next_user, redactor)
    return projection


def diagnose_projection(
    candidate: Candidate,
    events: Sequence[FullEvent],
    next_user: FullEvent | None,
) -> ProjectionClipping:
    """Measure which projection bounds clip a turn without altering projection behavior."""
    _, clipping = _build_projection(candidate, events, next_user, redactor=None)
    return clipping


def project_candidate(
    client: MemoryClient,
    candidate: Candidate,
    redactor: Redactor | None = None,
    blob_dir: Path | None = None,
) -> Projection:
    wanted = list(candidate.event_ids)
    if candidate.next_user_event_id:
        wanted.append(candidate.next_user_event_id)
    events = fetch_events(client, wanted, blob_dir)
    next_user = None
    if candidate.next_user_event_id:
        next_user = next((e for e in events if e.event_id == candidate.next_user_event_id), None)
    turn_events = [e for e in events if e.event_id != candidate.next_user_event_id]
    return build_projection(candidate, turn_events, next_user, redactor)


def diagnose_candidate(
    client: MemoryClient,
    candidate: Candidate,
    blob_dir: Path | None = None,
) -> ProjectionClipping:
    """Read-only clipping diagnostics for one candidate turn from its ledger events."""
    wanted = list(candidate.event_ids)
    if candidate.next_user_event_id:
        wanted.append(candidate.next_user_event_id)
    events = fetch_events(client, wanted, blob_dir)
    next_user = None
    if candidate.next_user_event_id:
        next_user = next((e for e in events if e.event_id == candidate.next_user_event_id), None)
    turn_events = [e for e in events if e.event_id != candidate.next_user_event_id]
    return diagnose_projection(candidate, turn_events, next_user)


_ENTRY_HEADER = re.compile(r"^\[(\d+)\] ", re.MULTILINE)
_OMITTED_TOOLS = re.compile(r"^\.\.\. (\d+) tool call\(s\) omitted \.\.\.$", re.MULTILINE)
_HEADER_TOOL_CALLS = re.compile(r"\btool_calls=(\d+)\b")
_HARNESS_NOTE = re.compile(r" \[\d+ harness block\(s\) removed\]$")
_SCAFFOLD_TAIL = re.compile(
    r"(?:\n\.\.\. \d+ tool call\(s\) omitted \.\.\.|\n\.\.\. \[projection cut\])+$"
)


def diagnose_projection_text(text: str) -> ProjectionClipping:
    """Fallback clipping detector over stored projection text when raw events are unavailable.

    `max_tool_calls` and `total_chars` are exact from scaffold markers; field-level bounds
    detect the trailing ellipsis added by `_clip`.
    """
    first_line = text.split("\n", 1)[0] if text else ""
    calls_match = _HEADER_TOOL_CALLS.search(first_line)
    tool_calls_total = int(calls_match.group(1)) if calls_match else 0
    omitted_match = _OMITTED_TOOLS.search(text)
    tool_calls_omitted = int(omitted_match.group(1)) if omitted_match else 0
    total_clipped = text.endswith("\n... [projection cut]")

    user_clipped = False
    assistant_clipped = False
    next_user_clipped = False
    tool_inputs_clipped = 0
    ok_results_clipped = 0
    err_results_clipped = 0

    starts = [(m.start(), m.end()) for m in _ENTRY_HEADER.finditer(text)]
    for i, (_start, body_start) in enumerate(starts):
        end = starts[i + 1][0] if i + 1 < len(starts) else len(text)
        body = _SCAFFOLD_TAIL.sub("", text[body_start:end].rstrip()).strip()
        if body.startswith("REQUEST "):
            core = _HARNESS_NOTE.sub("", body)
            if core.endswith("…"):
                user_clipped = True
        elif body.startswith("TOOL CALL "):
            if body.endswith("…"):
                tool_inputs_clipped += 1
        elif body.startswith("TOOL RESULT (ok): "):
            if body.endswith("…"):
                ok_results_clipped += 1
        elif body.startswith("TOOL RESULT (error): "):
            if body.endswith("…"):
                err_results_clipped += 1
        elif body.startswith("ASSISTANT (final): "):
            if body.endswith("…"):
                assistant_clipped = True
        elif body.startswith("NEXT MESSAGE ("):
            core = _HARNESS_NOTE.sub("", body)
            if core.endswith("…"):
                next_user_clipped = True

    return ProjectionClipping(
        user_chars=user_clipped,
        assistant_chars=assistant_clipped,
        tool_input_chars=tool_inputs_clipped > 0,
        ok_result_chars=ok_results_clipped > 0,
        err_result_chars=err_results_clipped > 0,
        max_tool_calls=tool_calls_omitted > 0,
        total_chars=total_clipped,
        next_user_chars=next_user_clipped,
        tool_calls_total=tool_calls_total,
        tool_calls_omitted=tool_calls_omitted,
        tool_inputs_clipped=tool_inputs_clipped,
        ok_results_clipped=ok_results_clipped,
        err_results_clipped=err_results_clipped,
        raw_projection_chars=len(text),
    )
