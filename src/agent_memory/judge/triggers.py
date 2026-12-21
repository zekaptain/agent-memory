"""Turn segmentation over the ledger and the deterministic failure triggers (`triggers_v4`).

A turn is a `user_msg` and everything up to the next `outcome` event in the same session.
Triggers read only what the ledger already records: canonical `payload.outcome_status` (or
legacy outcome reason / structured payload fields resolved through `HarnessProfile`),
tool-result error flags, and the next message. They never read the agent's own claims.

Every turn records how it closed: at its `outcome`, at the `next_message` that cut it off, or
at the `session_end` with neither. Clean controls (T0) must have completed; triggered strata
keep turns closed any way.

Every user message is tagged with who wrote it (see `provenance`). Harness-injected messages
open turns, so the agent's reaction to them is segmented, but those turns are not candidates
and a harness message never counts as "the next message". A correction from a person is T4;
the same words from a parent agent are T5.
"""

from __future__ import annotations

import json
import random
import re
import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

from ..capture.ids import NAMESPACE
from ..capture.record import OUTCOME_STATUSES, OutcomeStatus
from ..db import MemoryClient, sql_literal
from .harnesses import DEFAULT_PROFILE, HarnessProfile, profile_for
from .provenance import HUMAN, Caller, Provenance, message_provenance, strip_harness_blocks

TRIGGERS_VERSION = "triggers_v4"

# T1 cancelled, T2 error or provider failure, T3 tool error, T4 human correction,
# T5 parent-agent correction, T0 clean. Re-exported from DEFAULT_PROFILE.
COMPLETED_OUTCOMES = DEFAULT_PROFILE.completed_outcomes
CANCELLED_OUTCOMES = DEFAULT_PROFILE.cancelled_outcomes
PROVIDER_ERRORS = DEFAULT_PROFILE.provider_errors
INTERRUPTED_OUTCOMES = DEFAULT_PROFILE.interrupted_outcomes
STRATUM_PRIORITY = ("T2", "T1", "T3", "T4", "T5", "T0")
TRIGGERED_STRATA = ("T1", "T3", "T4", "T5")
CALLER_KINDS = ("human", "agent")
CLOSED_BY = ("outcome", "next_message", "session_end")
SNIPPET_CHARS = 500

# Matched case-insensitively against the first 500 characters of the user's next message.
CORRECTION_LEXICON: tuple[str, ...] = (
    r"^\s*no\b",
    r"\bthat'?s (?:not|wrong|incorrect)\b",
    r"\b(?:is|was) wrong\b",
    r"\brevert\b",
    r"\bundo\b",
    r"\bdidn'?t (?:work|ask|want|do|run|fix)\b",
    r"\bstill (?:fail|broken|not|doesn'?t|wrong)",
    r"\bnot what i (?:asked|meant|wanted)\b",
    r"\byou (?:broke|missed|ignored|skipped|forgot|removed|deleted)\b",
    r"\bwhy did you\b",
    r"\bstop\b",
    r"\bdon'?t do that\b",
    r"\bthat broke\b",
    r"\bgo back\b",
)
_CORRECTION = re.compile("|".join(f"(?:{p})" for p in CORRECTION_LEXICON), re.IGNORECASE)

_TURN_KINDS = ("user_msg", "assistant_msg", "tool_call", "tool_result", "outcome")

# Only user messages and outcomes carry a snippet; everything else is structure. Tool-call
# payloads hold whole file contents, so only the two fields segmentation needs are fetched.
# User snippets are taken after the harness blocks are removed, since a reminder alone can be
# longer than the snippet; a message truncated inside a block is finished from its blob.
# A session's project and start are the summary's, not its row's: the row holds what the
# first record received of the session knew, and that record need not be the session's first.
HARNESS_BLOCK_SQL = DEFAULT_PROFILE.harness_block_sql or "''"


def events_sql(
    *,
    sessions_table: Literal["session_summary", "sessions"] = "session_summary",
    session_ids: Sequence[str] | None = None,
    snippet_chars: int = SNIPPET_CHARS,
) -> str:
    """Build the compact turn-segmentation SELECT over `session_summary` or legacy `sessions`."""
    if sessions_table not in ("session_summary", "sessions"):
        raise ValueError(f"unsupported sessions table: {sessions_table!r}")
    if snippet_chars <= 0:
        raise ValueError(f"snippet_chars must be positive, got {snippet_chars!r}")
    kinds = ", ".join(f"'{k}'" for k in _TURN_KINDS)
    extra = ""
    if session_ids is not None:
        if not session_ids:
            extra = " AND 1 = 0"
        else:
            ids = ", ".join(sql_literal(s) for s in session_ids)
            extra = f" AND e.session_id IN ({ids})"
    block_sql = DEFAULT_PROFILE.harness_block_sql
    user_snippet_sql = (
        f"left(trim(regexp_replace(e.content, {block_sql}, '', 'gs')), {snippet_chars})"
        if block_sql
        else f"left(trim(e.content), {snippet_chars})"
    )
    return (
        "SELECT e.session_id::VARCHAR, s.project, e.event_id::VARCHAR, e.kind, e.seq, "
        "e.ts::VARCHAR, "
        f"CASE WHEN e.kind = 'user_msg' THEN {user_snippet_sql} "
        f"WHEN e.kind = 'outcome' THEN left(e.content, {snippet_chars}) END AS snippet, "
        "CASE WHEN e.kind = 'tool_call' THEN json_object('tool_name', "
        "json_extract_string(CAST(e.payload AS JSON), '$.tool_name')) "
        "WHEN e.kind = 'tool_result' THEN json_object('is_error', "
        "json_extract(CAST(e.payload AS JSON), '$.is_error')) "
        "WHEN e.kind = 'outcome' THEN json_object("
        "'outcome_status', json_extract_string(CAST(e.payload AS JSON), '$.outcome_status'), "
        "'result_kind', json_extract_string(CAST(e.payload AS JSON), '$.result_kind'), "
        "'stop_reason', json_extract_string(CAST(e.payload AS JSON), '$.stop_reason')) "
        "END::VARCHAR AS payload, "
        "e.parent_event_id::VARCHAR, s.started_at::VARCHAR, "
        "CASE WHEN e.kind = 'user_msg' AND e.truncated THEN e.blob_ref END AS blob_ref "
        f"FROM events e JOIN {sessions_table} s USING (session_id) "
        f"WHERE e.kind IN ({kinds}){extra} "
        "ORDER BY e.session_id, e.ts, e.seq, e.recorded_at"
    )


@dataclass(frozen=True)
class TurnEvent:
    event_id: str
    kind: str
    seq: int
    ts: str
    snippet: str | None = None
    payload: dict[str, Any] | None = None
    parent_event_id: str | None = None


@dataclass
class Turn:
    session_id: str
    project: str | None
    session_started_at: str | None
    events: list[TurnEvent] = field(default_factory=list)
    outcome_reason: str | None = None
    next_user: TurnEvent | None = None
    caller: Caller = HUMAN
    agent_id: str | None = None

    @property
    def user_event(self) -> TurnEvent:
        return self.events[0]

    @property
    def turn_id(self) -> str:
        return self.user_event.event_id

    @property
    def opener_provenance(self) -> Provenance:
        if self.agent_id is None:
            return message_provenance(self.user_event.snippet, self.caller.kind)
        return message_provenance(self.user_event.snippet, self.caller.kind, agent_id=self.agent_id)

    @property
    def next_provenance(self) -> Provenance | None:
        if self.next_user is None:
            return None
        if self.agent_id is None:
            return message_provenance(self.next_user.snippet, self.caller.kind)
        return message_provenance(self.next_user.snippet, self.caller.kind, agent_id=self.agent_id)

    @property
    def closed_by(self) -> str:
        if self.outcome_reason is not None:
            return "outcome"
        return "next_message" if self.next_user is not None else "session_end"

    def of_kind(self, kind: str) -> list[TurnEvent]:
        return [e for e in self.events if e.kind == kind]


def parse_payload(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    if isinstance(raw, dict):
        return raw
    try:
        value = json.loads(raw)
    except (TypeError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def rows_to_turn_events(
    rows: Iterable[tuple[Any, ...]],
    *,
    blob_dir: Path | None = None,
) -> list[tuple[str, str | None, str | None, TurnEvent]]:
    """Decode raw rows from `events_sql` into compact segmentation tuples."""
    out: list[tuple[str, str | None, str | None, TurnEvent]] = []
    for sid, project, eid, kind, seq, ts, snippet, payload, parent, started, blob_ref in rows:
        if blob_ref and blob_dir is not None and _needs_blob(snippet):
            snippet = user_snippet(read_blob(blob_dir, str(blob_ref)))
        event = TurnEvent(
            event_id=str(eid),
            kind=str(kind),
            seq=int(seq or 0),
            ts=str(ts),
            snippet=snippet,
            payload=parse_payload(payload),
            parent_event_id=str(parent) if parent else None,
        )
        out.append((str(sid), project, str(started) if started else None, event))
    return out


def fetch_turn_events(
    client: MemoryClient,
    *,
    session_ids: Sequence[str] | None = None,
    blob_dir: Path | None = None,
) -> list[tuple[str, str | None, str | None, TurnEvent]]:
    """Compact event rows for segmentation: (session_id, project, session_started_at, event)."""
    if session_ids is not None and not session_ids:
        return []
    _, rows = client.query(events_sql(session_ids=session_ids))
    return rows_to_turn_events(rows, blob_dir=blob_dir)


def _needs_blob(snippet: str | None) -> bool:
    """The inline 4 KiB ended inside a harness block, so the message itself is in the blob."""
    return not snippet or snippet.lstrip().startswith("<system-")


def read_blob(blob_dir: Path, blob_ref: str) -> str | None:
    try:
        return (blob_dir / blob_ref).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def user_snippet(content: str | None, *, agent_id: str | None = None) -> str:
    body, _ = strip_harness_blocks(content, agent_id=agent_id)
    return body[:SNIPPET_CHARS]


def segment_turns(
    rows: Iterable[tuple[str, str | None, str | None, TurnEvent]],
    callers: Mapping[str, Caller] | None = None,
    *,
    agents: Mapping[str, str] | None = None,
) -> list[Turn]:
    """Group ordered events into turns. A turn closes at its outcome or at the next user message.
    The next message of a turn is the next one a person or a parent agent wrote."""
    turns: list[Turn] = []
    by_session: dict[str, list[Turn]] = {}
    current: Turn | None = None
    current_sid: str | None = None
    for sid, project, started, event in rows:
        if sid != current_sid:
            current = None
            current_sid = sid
        if event.kind == "user_msg":
            current = Turn(
                session_id=sid,
                project=project,
                session_started_at=started,
                caller=(callers or {}).get(sid, HUMAN),
                agent_id=(agents or {}).get(sid),
            )
            current.events.append(event)
            turns.append(current)
            by_session.setdefault(sid, []).append(current)
            continue
        if current is None:
            continue  # tool traffic before the first user message
        if event.kind == "outcome":
            if current.outcome_reason is None:
                current.events.append(event)
                current.outcome_reason = (event.snippet or "").strip() or None
            continue
        if current.outcome_reason is None:
            current.events.append(event)
    for session_turns in by_session.values():
        next_user = None
        for turn in reversed(session_turns):
            turn.next_user = next_user
            if turn.opener_provenance != "harness":
                next_user = turn.user_event
    return turns


def is_correction(text: str | None) -> bool:
    return bool(text) and _CORRECTION.search(text[:SNIPPET_CHARS]) is not None


def tool_error_facts(turn: Turn) -> dict[str, Any]:
    """Counts the rules judge and the projection share: errors, repeats, tools used."""
    calls = {e.event_id: e for e in turn.of_kind("tool_call")}
    tools_used: list[str] = []
    for call in calls.values():
        name = (call.payload or {}).get("tool_name")
        if name and name not in tools_used:
            tools_used.append(str(name))
    error_tools: list[str] = []
    ok_after_error = False
    last_result_ok: bool | None = None
    for result in turn.of_kind("tool_result"):
        is_error = bool((result.payload or {}).get("is_error"))
        parent = calls.get(result.parent_event_id or "")
        name = str((parent.payload or {}).get("tool_name") or "tool") if parent else "tool"
        if is_error:
            error_tools.append(name)
            ok_after_error = False
        elif error_tools:
            ok_after_error = True
        last_result_ok = not is_error
    repeated = any(error_tools.count(t) >= 2 for t in set(error_tools))
    return {
        "tool_count": len(calls),
        "tool_error_count": len(error_tools),
        "error_tools": error_tools,
        "repeated_tool_error": repeated,
        "recovered_after_error": ok_after_error,
        "last_result_ok": last_result_ok,
        "tools": tools_used,
    }


def _outcome_signals(turn: Turn, profile: HarnessProfile) -> set[str]:
    signals: set[str] = set()
    if turn.outcome_reason:
        signals.add(turn.outcome_reason)
    for event in turn.of_kind("outcome"):
        payload = event.payload or {}
        for key in profile.outcome_payload_keys:
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                signals.add(value.strip())
    return signals


def classify_outcome(turn: Turn) -> OutcomeStatus | None:
    """Resolve a turn's canonical outcome status: explicit `payload.outcome_status` first,
    else legacy signals resolved under the turn's harness profile."""
    for event in turn.of_kind("outcome"):
        raw = (event.payload or {}).get("outcome_status")
        if isinstance(raw, str):
            status = raw.strip()
            if status in OUTCOME_STATUSES:
                return cast(OutcomeStatus, status)
    profile = profile_for(turn.agent_id)
    signals = _outcome_signals(turn, profile)
    if signals & profile.provider_errors:
        return "error"
    if signals & profile.cancelled_outcomes:
        return "cancelled"
    if signals & profile.interrupted_outcomes:
        return "interrupted"
    if signals & profile.completed_outcomes:
        return "completed"
    return None


def trigger_flags(turn: Turn) -> list[str]:
    flags: list[str] = []
    status = classify_outcome(turn)
    if status == "cancelled":
        flags.append("T1")
    elif status == "error":
        flags.append("T2")
    if any((e.payload or {}).get("is_error") for e in turn.of_kind("tool_result")):
        flags.append("T3")
    if turn.next_user is not None and is_correction(turn.next_user.snippet):
        flags.append("T4" if turn.next_provenance == "human" else "T5")
    if not flags and status == "completed":
        flags.append("T0")
    return flags


def stratum_of(flags: Sequence[str]) -> str | None:
    for s in STRATUM_PRIORITY:
        if s in flags:
            return s
    return None


@dataclass(frozen=True)
class Candidate:
    item_id: str
    session_id: str
    project: str | None
    session_started_at: str | None
    turn_event_id: str
    event_ids: list[str]
    next_user_event_id: str | None
    outcome_reason: str | None
    flags: list[str]
    stratum: str
    facts: dict[str, Any]
    caller: str = "human"  # who started the session: human, or agent
    caller_role: str | None = None  # the spawned droid's role when caller is agent
    opener_provenance: str = "human"
    next_provenance: str | None = None
    closed_by: str = "outcome"  # outcome, next_message, or session_end
    agent_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def closed_by_of(item: Mapping[str, Any]) -> str:
    """How an item's turn closed, derived for items written before `closed_by` was recorded."""
    value = item.get("closed_by")
    if value in CLOSED_BY:
        return str(value)
    if item.get("outcome_reason"):
        return "outcome"
    return "next_message" if item.get("next_user_event_id") else "session_end"


def item_id_for(session_id: str, turn_event_id: str) -> str:
    return str(uuid.uuid5(NAMESPACE, f"judge/{session_id}/{turn_event_id}"))


def candidates_from_turns(turns: Iterable[Turn]) -> list[Candidate]:
    """Every turn a person or a parent agent opened that has an outcome or a trigger and did
    some work. Order is stable."""
    out = []
    for turn in turns:
        if not turn.of_kind("assistant_msg") and not turn.of_kind("tool_call"):
            continue
        if turn.opener_provenance == "harness":
            continue
        flags = trigger_flags(turn)
        stratum = stratum_of(flags)
        if stratum is None:
            continue
        out.append(
            Candidate(
                item_id=item_id_for(turn.session_id, turn.turn_id),
                session_id=turn.session_id,
                project=turn.project,
                session_started_at=turn.session_started_at,
                turn_event_id=turn.turn_id,
                event_ids=[e.event_id for e in turn.events],
                next_user_event_id=turn.next_user.event_id if turn.next_user else None,
                outcome_reason=turn.outcome_reason,
                flags=flags,
                stratum=stratum,
                facts={
                    **tool_error_facts(turn),
                    "caller": turn.caller.label,
                    "closed_by": turn.closed_by,
                },
                caller=turn.caller.kind,
                caller_role=turn.caller.role,
                opener_provenance=turn.opener_provenance,
                next_provenance=turn.next_provenance,
                closed_by=turn.closed_by,
                agent_id=turn.agent_id,
            )
        )
    return out


def sample_candidates(
    candidates: Sequence[Candidate],
    *,
    n: int,
    seed: int,
    clean_share: float = 0.25,
    human_share: float = 0.5,
) -> list[Candidate]:
    """Seeded and stratified twice: `human_share` of n from sessions a person started and the
    rest from sessions an agent started (either side back-fills the other when short), then
    within each side every T2, the triggered budget split across T1/T3/T4/T5, and
    `clean_share` from clean controls. Short strata are back-filled from the others."""
    rng = random.Random(seed)
    human = [c for c in candidates if c.caller == "human"]
    agent = [c for c in candidates if c.caller != "human"]
    n_human = min(round(n * human_share), len(human))
    n_agent = min(n - n_human, len(agent))
    n_human = min(n - n_agent, len(human))
    return _sample_strata(human, n_human, rng, clean_share) + _sample_strata(
        agent, n_agent, rng, clean_share
    )


def _sample_strata(
    candidates: Sequence[Candidate], n: int, rng: random.Random, clean_share: float
) -> list[Candidate]:
    if n <= 0:
        return []
    pools: dict[str, list[Candidate]] = {s: [] for s in STRATUM_PRIORITY}
    for c in candidates:
        pools[c.stratum].append(c)
    for pool in pools.values():
        pool.sort(key=lambda c: c.item_id)
        rng.shuffle(pool)
    n_clean = min(round(n * clean_share), len(pools["T0"]))
    n_triggered = n - n_clean
    chosen: list[Candidate] = pools["T2"][:n_triggered]
    remaining = n_triggered - len(chosen)
    rest = {s: pools[s] for s in TRIGGERED_STRATA}
    while remaining > 0 and any(rest.values()):
        for s in TRIGGERED_STRATA:
            if remaining <= 0:
                break
            if rest[s]:
                chosen.append(rest[s].pop())
                remaining -= 1
    # Triggered strata ran dry: fill from clean turns so the sample keeps its size.
    chosen += pools["T0"][: n_clean + remaining]
    return chosen
