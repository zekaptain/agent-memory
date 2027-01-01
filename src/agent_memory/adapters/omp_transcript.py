"""omp (oh-my-pi) historical transcript importer for ~/.omp/agent/sessions/**/*.jsonl.

Keeps deterministic (kind, source_key) identity parity with the live TypeScript extension
(`src/agent_memory/adapters/omp/mapper.ts`) so importing historical transcripts is
idempotent with live-captured sessions.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from dataclasses import asdict, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from ..capture import identity
from ..capture.record import OutcomeStatus, Record, SessionInfo, now, parse_ts
from .base import (
    UnsupportedTranscript,
    build_observation,
    iter_jsonl,
    placed_record,
    project_of,
    render_tool_call,
    with_model,
)

AGENT_ID = "oh-my-pi"
ADAPTER_VERSION = "omp_transcript_v1"

# Metadata and auxiliary entry types observed in real omp v3 session files.
# These do not emit conversation events and are not reported as unsupported.
_KNOWN_NON_EVENT_TYPES = frozenset(
    {
        "title",
        "model_change",
        "thinking_level_change",
        "custom",
        "custom_message",
        "model_usage",
        "title_change",
        "credential_pin",
        "session_init",
        "branch_summary",
        "label",
    }
)

_USAGE_KEYS = ("input", "output", "cacheRead", "cacheWrite", "totalTokens")
# Real omp v3 files place `session` on line 1 (or line 2 after `title`).
_HEADER_SCAN_LIMIT = 16


def _compact(mapping: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in mapping.items() if v is not None}


def _parse_omp_ts(value: Any) -> datetime | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        if not math.isfinite(value):
            return None
        seconds = float(value) / 1000.0 if abs(value) > 1e11 else float(value)
        try:
            return datetime.fromtimestamp(seconds, tz=UTC)
        except (OSError, OverflowError, ValueError):
            return None
    if isinstance(value, str) and value.strip():
        try:
            return parse_ts(value.strip())
        except ValueError:
            return None
    return None


def _format_model(provider: Any, model_id: Any) -> str | None:
    if not isinstance(model_id, str) or not model_id.strip():
        return None
    mid = model_id.strip()
    if isinstance(provider, str) and provider.strip():
        prov = provider.strip()
        if mid == prov or mid.startswith(f"{prov}/"):
            return mid
        return f"{prov}/{mid}"
    return mid


def _extract_tool_commands(details: Any) -> list[dict[str, Any]] | None:
    """Extract structured MCP tool-command entries from omp bash toolResult.details.

    Preserves ``mode`` so attribution and accounting can ignore non-execution
    invocations (such as ``--help`` inspections) while keeping the transcript record.
    """
    if not isinstance(details, Mapping):
        return None
    raw_commands = details.get("toolCommands")
    if not isinstance(raw_commands, list):
        return None
    extracted: list[dict[str, Any]] = []
    for item in raw_commands:
        if not isinstance(item, Mapping):
            continue
        inner = item.get("inner")
        has_inner = isinstance(inner, Mapping)
        inner_map = inner if has_inner else {}
        exit_code = item.get("exitCode")
        args = item.get("args")
        entry = _compact(
            {
                "tool": item.get("tool") if isinstance(item.get("tool"), str) else None,
                "mode": item.get("mode") if isinstance(item.get("mode"), str) else None,
                "exit_code": (
                    exit_code
                    if isinstance(exit_code, int) and not isinstance(exit_code, bool)
                    else None
                ),
                "has_inner": has_inner,
                "args": dict(args) if isinstance(args, Mapping) else args,
                "mcp_server": (
                    inner_map.get("serverName")
                    if isinstance(inner_map.get("serverName"), str)
                    else None
                ),
                "mcp_tool_name": (
                    inner_map.get("mcpToolName")
                    if isinstance(inner_map.get("mcpToolName"), str)
                    else None
                ),
                "is_error": (
                    bool(inner_map.get("isError")) if inner_map.get("isError") is not None else None
                ),
                "raw_content": inner_map.get("rawContent"),
                "structured_content": inner_map.get("structuredContent"),
            }
        )
        if entry:
            extracted.append(entry)
    return extracted or None


def _pick_usage(usage: Any) -> dict[str, int | float] | None:
    if not isinstance(usage, Mapping):
        return None
    picked: dict[str, int | float] = {}
    for key in _USAGE_KEYS:
        val = usage.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            picked[key] = val
    return picked or None


def _extract_user_or_tool_content(content: Any) -> tuple[str, list[str]]:
    """Extract text and non-text part types for user/toolResult messages."""
    if isinstance(content, str):
        return content, []
    if not isinstance(content, list):
        return "", []
    texts: list[str] = []
    non_text_types: list[str] = []
    for part in content:
        if isinstance(part, str):
            if part:
                texts.append(part)
            continue
        if not isinstance(part, Mapping):
            continue
        ptype = part.get("type")
        if ptype == "text" and isinstance(part.get("text"), str):
            if part["text"]:
                texts.append(part["text"])
        elif ptype in {"toolCall", "thinking"}:
            continue
        elif isinstance(ptype, str):
            non_text_types.append(ptype)
    return "\n".join(texts), non_text_types


def _extract_assistant_parts(
    content: Any, *, include_thinking: bool
) -> tuple[str, list[tuple[int, Mapping[str, Any]]], list[str]]:
    """Single-pass extraction of assistant reply text, toolCall parts, and thinking blocks."""
    if isinstance(content, str):
        return content, [], []
    if not isinstance(content, list):
        return "", [], []
    texts: list[str] = []
    tool_calls: list[tuple[int, Mapping[str, Any]]] = []
    thinkings: list[str] = []
    for idx, part in enumerate(content):
        if isinstance(part, str):
            if part:
                texts.append(part)
            continue
        if not isinstance(part, Mapping):
            continue
        ptype = part.get("type")
        if ptype == "text" and isinstance(part.get("text"), str):
            if part["text"]:
                texts.append(part["text"])
        elif ptype == "toolCall":
            tool_calls.append((idx, part))
        elif ptype == "thinking" and include_thinking:
            thinking_text = part.get("thinking")
            if isinstance(thinking_text, str) and thinking_text:
                thinkings.append(thinking_text)
    return "\n".join(texts), tool_calls, thinkings


def _stop_reason_to_result_kind(stop_reason: str | None, closed_by: str) -> str:
    if closed_by == "session_shutdown":
        return "aborted" if stop_reason == "aborted" else "interrupted"
    if stop_reason == "stop":
        return "text"
    if stop_reason == "aborted":
        return "aborted"
    if stop_reason == "error":
        return "error"
    if stop_reason == "length":
        return "length"
    if stop_reason == "toolUse" and closed_by == "agent_end":
        return "interrupted"
    return stop_reason or "completed"


def _to_outcome_status(
    stop_reason: str | None, result_kind: str, closed_by: str
) -> OutcomeStatus | None:
    if stop_reason == "error" or result_kind == "error":
        return "error"
    if stop_reason == "aborted" or result_kind == "aborted" or closed_by == "session_shutdown":
        return "cancelled"
    if result_kind == "interrupted":
        return "interrupted"
    if stop_reason == "stop" or result_kind == "completed":
        return "completed"
    return None


def _bad_line(hsid: str, path: Path, number: int, raw: str) -> Record:
    return Record(
        agent_id=AGENT_ID,
        harness_session_id=hsid,
        kind="capture_error",
        source_key=f"transcript:{path.name}:{number}",
        ts=now(),
        content=f"unreadable transcript line {number} in {path.name}",
        payload={"line": raw[:2000], "line_number": number, "file": path.name},
    )


class OmpAdapter:
    """Import historical omp session transcripts (`.jsonl`)."""

    agent_id = AGENT_ID

    def from_hook(self, payload: dict[str, Any]) -> list[Record]:
        raise ValueError(
            "omp live capture uses `mem records` via its extension, not `mem event`; "
            "use `mem ingest --harness omp --transcript <path>` for historical transcripts"
        )

    def transcript_due(self, payload: dict[str, Any]) -> Path | None:
        return None

    def from_transcript(
        self,
        path: Path,
        *,
        since_key: str | None = None,
        since_line: int | None = None,
        include_thinking: bool = False,
    ) -> list[Record]:
        if path.suffix != ".jsonl":
            raise UnsupportedTranscript(f"{path}: expected a .jsonl session transcript")

        source_hash = hashlib.sha256()
        line_iter = iter(iter_jsonl(path))
        prefix: list[tuple[int, dict[str, Any] | None, str]] = []
        session_header: dict[str, Any] | None = None
        initial_title: str | None = None

        # Scan only the small leading header prefix to validate the file before streaming.
        for number, entry, raw in line_iter:
            source_hash.update(raw.encode("utf-8"))
            prefix.append((number, entry, raw))
            if entry is not None:
                etype = entry.get("type")
                if etype == "title" and initial_title is None:
                    raw_title = entry.get("title")
                    if isinstance(raw_title, str) and raw_title.strip():
                        initial_title = raw_title.strip()
                elif etype == "session":
                    session_header = entry
                    break
            if len(prefix) >= _HEADER_SCAN_LIMIT:
                break

        if session_header is None:
            raise UnsupportedTranscript(
                f"{path}: not an omp session transcript (missing 'session' header entry)"
            )

        raw_hsid = session_header.get("id")
        hsid = raw_hsid.strip() if isinstance(raw_hsid, str) and raw_hsid.strip() else path.stem

        cwd = session_header.get("cwd") if isinstance(session_header.get("cwd"), str) else None
        header_title = session_header.get("title")
        if initial_title is None and isinstance(header_title, str) and header_title.strip():
            initial_title = header_title.strip()

        session_meta: dict[str, Any] = _compact(
            {
                "session_file": str(path),
                "parent_session_file": session_header.get("parentSession"),
                "session_version": session_header.get("version"),
                "title": initial_title,
            }
        )
        session = SessionInfo(
            cwd=cwd,
            project=project_of(cwd),
            started_at=_parse_omp_ts(session_header.get("timestamp")),
            metadata=session_meta or None,
        )

        records: list[Record] = []
        session_start_idx: int | None = None
        model: str | None = None
        meta_updated = False
        skipping = since_key is not None
        emit_start = 0
        parse_errors: list[dict[str, Any]] = []
        unsupported: set[str] = set()
        range_start = 1
        range_end = 0
        cursor_end: str | None = None
        last_ts: datetime | None = None
        last_entry_id: str | None = None
        seq = 0

        # Active turn tracking for canonical outcome emission matching mapper.ts.
        turn_active = False
        turn_prompt_entry_id: str | None = None
        turn_start_index = 0
        turn_last_stop_reason: str | None = None
        turn_last_error_message: str | None = None
        turn_last_entry_id: str | None = None
        turn_last_ts: datetime | None = None
        turn_assistant_steps = 0

        def next_seq() -> int:
            nonlocal seq
            seq += 1
            return seq

        def resolve_ts(primary: Any, fallback: Any = None) -> datetime:
            nonlocal last_ts
            parsed = _parse_omp_ts(primary) or _parse_omp_ts(fallback)
            if parsed is not None:
                if last_ts is None:
                    records[:] = [
                        placed_record(rec, parsed - timedelta(milliseconds=1)) for rec in records
                    ]
                last_ts = parsed
                return parsed
            if last_ts is not None:
                last_ts = last_ts + timedelta(milliseconds=1)
                return last_ts
            return now()

        def close_turn(closed_by: str, *, close_ts: datetime | None = None) -> None:
            nonlocal turn_active, turn_prompt_entry_id, turn_last_stop_reason
            nonlocal turn_last_error_message, turn_last_entry_id, turn_last_ts
            nonlocal turn_assistant_steps
            if not turn_active or turn_prompt_entry_id is None:
                return
            stop_reason = turn_last_stop_reason
            effective_closed_by = closed_by
            if closed_by == "auto":
                effective_closed_by = "session_stop" if stop_reason == "stop" else "agent_end"
            result_kind = _stop_reason_to_result_kind(stop_reason, effective_closed_by)
            outcome_status = _to_outcome_status(stop_reason, result_kind, effective_closed_by)
            for idx in range(turn_start_index, len(records)):
                rec = records[idx]
                records[idx] = replace(
                    rec,
                    attribution={
                        **(rec.attribution or {}),
                        "turn_id": turn_prompt_entry_id,
                        "turn_complete": result_kind == "text",
                    },
                )
            reason_text = (
                turn_last_error_message or "session_shutdown"
                if effective_closed_by == "session_shutdown"
                else turn_last_error_message or stop_reason or result_kind
            )
            outcome_ts = close_ts or turn_last_ts or last_ts or now()
            records.append(
                Record(
                    agent_id=AGENT_ID,
                    harness_session_id=hsid,
                    kind="outcome",
                    source_key=f"turn:{turn_prompt_entry_id}",
                    role="harness",
                    ts=outcome_ts,
                    seq=next_seq(),
                    content=reason_text,
                    payload=_compact(
                        {
                            "closed_by": effective_closed_by,
                            "outcome_status": outcome_status,
                            "result_kind": result_kind,
                            "stop_reason": stop_reason,
                            "turn_id": max(0, turn_assistant_steps - 1),
                            "prompt_entry_id": turn_prompt_entry_id,
                            "last_reply_entry_id": turn_last_entry_id,
                        }
                    ),
                )
            )
            turn_active = False
            turn_prompt_entry_id = None
            turn_last_stop_reason = None
            turn_last_error_message = None
            turn_last_entry_id = None
            turn_last_ts = None
            turn_assistant_steps = 0

        def skip_through(number: int, entry_id: Any) -> None:
            nonlocal skipping, emit_start, range_start
            emit_start = len(records)
            if (
                entry_id == since_key
                if since_line is None
                else number == since_line and cursor_end == since_key
            ):
                skipping = False
                range_start = number + 1

        def process_line(number: int, entry: dict[str, Any] | None, raw: str) -> None:
            nonlocal range_end, cursor_end, last_entry_id, model, session, meta_updated
            nonlocal session_start_idx
            nonlocal turn_active, turn_prompt_entry_id, turn_start_index
            nonlocal turn_last_stop_reason, turn_last_error_message
            nonlocal turn_last_entry_id, turn_last_ts, turn_assistant_steps

            range_end = number
            if entry is None:
                parse_errors.append({"line": number, "reason_code": "invalid_json_object"})
                records.append(_bad_line(hsid, path, number, raw))
                if skipping:
                    skip_through(number, None)
                return

            entry_type = entry.get("type")
            entry_id = entry.get("id")
            if isinstance(entry_id, str) and entry_id:
                last_entry_id = entry_id

            if entry_type == "session":
                ts = resolve_ts(entry.get("timestamp"))
                session_start_idx = len(records)
                records.append(
                    Record(
                        agent_id=AGENT_ID,
                        harness_session_id=hsid,
                        kind="session_start",
                        source_key=identity.session_start_key(hsid),
                        role="harness",
                        ts=ts,
                        seq=next_seq(),
                        content=initial_title,
                        payload={"source": "transcript"},
                        session=SessionInfo(
                            cwd=session.cwd,
                            project=session.project,
                            started_at=ts,
                            metadata=dict(session_meta) if session_meta else None,
                        ),
                    )
                )
            elif entry_type == "model_change":
                if not model:
                    model = _format_model(entry.get("provider"), entry.get("modelId"))
            elif entry_type == "session_init":
                agent_name = entry.get("agent")
                if isinstance(agent_name, str) and agent_name.strip():
                    session_meta["agent_name"] = agent_name.strip()
                    session = replace(session, metadata=dict(session_meta))
                    meta_updated = True
            elif entry_type == "message":
                msg = entry.get("message")
                if isinstance(msg, Mapping):
                    role = msg.get("role")
                    msg_entry_id = (
                        entry_id if isinstance(entry_id, str) and entry_id else f"message:{number}"
                    )
                    ts = resolve_ts(entry.get("timestamp"), msg.get("timestamp"))

                    if role == "user":
                        if turn_active and turn_assistant_steps > 0:
                            close_turn("auto")
                        turn_active = True
                        turn_prompt_entry_id = msg_entry_id
                        turn_start_index = len(records)
                        turn_last_stop_reason = None
                        turn_last_error_message = None
                        turn_last_entry_id = None
                        turn_last_ts = ts
                        turn_assistant_steps = 0

                        text, non_text_types = _extract_user_or_tool_content(msg.get("content"))
                        content = text or (
                            f"[{', '.join(non_text_types)}]" if non_text_types else ""
                        )
                        records.append(
                            Record(
                                agent_id=AGENT_ID,
                                harness_session_id=hsid,
                                kind="user_msg",
                                source_key=identity.prompt_key(msg_entry_id, ts),
                                role="user",
                                ts=ts,
                                seq=next_seq(),
                                content=content,
                                payload=_compact(
                                    {
                                        "attribution": msg.get("attribution"),
                                        "content_parts": non_text_types or None,
                                    }
                                )
                                or None,
                                attribution={"message_id": msg_entry_id},
                            )
                        )
                    elif role == "assistant":
                        if not model:
                            model = _format_model(msg.get("provider"), msg.get("model"))
                        text, tool_calls, thinkings = _extract_assistant_parts(
                            msg.get("content"), include_thinking=include_thinking
                        )
                        has_tool_calls = bool(tool_calls)

                        if text:
                            records.append(
                                Record(
                                    agent_id=AGENT_ID,
                                    harness_session_id=hsid,
                                    kind="assistant_msg",
                                    source_key=identity.reply_key(msg_entry_id),
                                    role="assistant",
                                    ts=ts,
                                    seq=next_seq(),
                                    content=text,
                                    payload=_compact(
                                        {
                                            "model": msg.get("model"),
                                            "provider": msg.get("provider"),
                                            "stop_reason": msg.get("stopReason"),
                                            "turn_index": turn_assistant_steps,
                                            "response_id": msg.get("responseId"),
                                            "usage": _pick_usage(msg.get("usage")),
                                        }
                                    )
                                    or None,
                                    attribution={
                                        "message_id": msg_entry_id,
                                        "has_tool_calls": has_tool_calls,
                                    },
                                )
                            )

                        for part_idx, part in tool_calls:
                            call_id = part.get("id")
                            key = (
                                identity.tool_call_key(call_id)
                                if isinstance(call_id, str) and call_id
                                else f"{msg_entry_id}#tool_call:{part_idx}"
                            )
                            tool_name = part.get("name")
                            tool_input = part.get("arguments")
                            records.append(
                                Record(
                                    agent_id=AGENT_ID,
                                    harness_session_id=hsid,
                                    kind="tool_call",
                                    source_key=key,
                                    role="assistant",
                                    ts=ts,
                                    seq=next_seq(),
                                    content=render_tool_call(
                                        tool_name if isinstance(tool_name, str) else None,
                                        tool_input,
                                    ),
                                    payload=_compact(
                                        {
                                            "tool_name": tool_name,
                                            "tool_input": tool_input,
                                            "intent": part.get("intent"),
                                        }
                                    )
                                    or None,
                                    attribution={
                                        "message_id": msg_entry_id,
                                        "has_tool_calls": has_tool_calls,
                                    },
                                )
                            )

                        for thinking_text in thinkings:
                            records.append(
                                Record(
                                    agent_id=AGENT_ID,
                                    harness_session_id=hsid,
                                    kind="assistant_msg",
                                    source_key=identity.thinking_key(msg_entry_id),
                                    role="assistant",
                                    ts=ts,
                                    seq=next_seq(),
                                    content=thinking_text,
                                    payload={"part": "thinking"},
                                    attribution={
                                        "message_id": msg_entry_id,
                                        "has_tool_calls": has_tool_calls,
                                    },
                                )
                            )

                        if turn_active:
                            stop_reason = msg.get("stopReason")
                            turn_last_stop_reason = (
                                stop_reason if isinstance(stop_reason, str) else None
                            )
                            err_msg = msg.get("errorMessage")
                            turn_last_error_message = err_msg if isinstance(err_msg, str) else None
                            turn_last_entry_id = msg_entry_id
                            turn_last_ts = _parse_omp_ts(msg.get("completedAt")) or ts
                            turn_assistant_steps += 1
                            if turn_last_stop_reason in {"stop", "error", "aborted", "length"}:
                                close_turn("auto", close_ts=turn_last_ts)
                    elif role == "toolResult":
                        tool_call_id = msg.get("toolCallId")
                        if isinstance(tool_call_id, str) and tool_call_id:
                            text, _ = _extract_user_or_tool_content(msg.get("content"))
                            details = msg.get("details")
                            mcp_server = (
                                details.get("serverName")
                                if isinstance(details, Mapping)
                                and isinstance(details.get("serverName"), str)
                                else None
                            )
                            mcp_tool_name = (
                                details.get("mcpToolName")
                                if isinstance(details, Mapping)
                                and isinstance(details.get("mcpToolName"), str)
                                else None
                            )
                            tool_commands = _extract_tool_commands(details)
                            records.append(
                                Record(
                                    agent_id=AGENT_ID,
                                    harness_session_id=hsid,
                                    kind="tool_result",
                                    source_key=identity.tool_result_key(tool_call_id),
                                    role="tool",
                                    parent_key=identity.tool_call_key(tool_call_id),
                                    parent_kind="tool_call",
                                    ts=ts,
                                    seq=next_seq(),
                                    content=text,
                                    payload=_compact(
                                        {
                                            "tool_name": msg.get("toolName"),
                                            "is_error": bool(msg.get("isError")),
                                            "mcp_server": mcp_server,
                                            "mcp_tool_name": mcp_tool_name,
                                            "tool_commands": tool_commands,
                                            "message_id": msg_entry_id,
                                        }
                                    ),
                                )
                            )
                    # Non-conversation roles (`fileMention`, `developer`, `custom`) are ignored.
            elif entry_type == "compaction":
                ts = resolve_ts(entry.get("timestamp"))
                comp_key = (
                    entry_id if isinstance(entry_id, str) and entry_id else f"compaction:{number}"
                )
                summary = entry.get("summary") or entry.get("shortSummary")
                short_summary = entry.get("shortSummary")
                records.append(
                    Record(
                        agent_id=AGENT_ID,
                        harness_session_id=hsid,
                        kind="compaction",
                        source_key=comp_key,
                        role="harness",
                        ts=ts,
                        seq=next_seq(),
                        content=summary if isinstance(summary, str) and summary else None,
                        payload=_compact(
                            {
                                "from_extension": bool(entry.get("fromExtension")),
                                "method": entry.get("method"),
                                "tokens_before": entry.get("tokensBefore"),
                                "tokens_after": entry.get("tokensAfter"),
                                "first_kept_entry_id": entry.get("firstKeptEntryId"),
                                "parent_entry_id": entry.get("parentId"),
                                "short_summary": (
                                    short_summary
                                    if isinstance(short_summary, str)
                                    and short_summary != entry.get("summary")
                                    else None
                                ),
                            }
                        )
                        or None,
                    )
                )
            elif entry_type == "custom" and entry.get("customType") == "session_exit":
                data = entry.get("data") if isinstance(entry.get("data"), Mapping) else {}
                ts = resolve_ts(entry.get("timestamp"), data.get("recordedAt"))
                if turn_active and turn_assistant_steps > 0:
                    close_turn(
                        "session_stop" if turn_last_stop_reason == "stop" else "session_shutdown",
                        close_ts=ts,
                    )
                records.append(
                    Record(
                        agent_id=AGENT_ID,
                        harness_session_id=hsid,
                        kind="session_end",
                        source_key=f"session_end:{last_entry_id or hsid}",
                        role="harness",
                        ts=ts,
                        seq=next_seq(),
                        payload=_compact(
                            {
                                "source": "transcript",
                                "leaf_id": last_entry_id,
                                "exit_kind": data.get("kind"),
                                "exit_reason": data.get("reason"),
                            }
                        ),
                    )
                )
            elif entry_type not in _KNOWN_NON_EVENT_TYPES:
                unsupported.add(str(entry_type))

            if isinstance(entry_id, str) and entry_id:
                cursor_end = entry_id
            if skipping:
                skip_through(number, entry_id)

        for number, entry, raw in prefix:
            process_line(number, entry, raw)
        prefix.clear()
        for number, entry, raw in line_iter:
            source_hash.update(raw.encode("utf-8"))
            process_line(number, entry, raw)

        if turn_active and turn_assistant_steps > 0:
            close_turn("auto")
            if not skipping and range_start > range_end:
                emit_start = len(records)

        if skipping and since_line is not None:
            return self.from_transcript(path, include_thinking=include_thinking)
        if skipping:
            raise ValueError("since_key was not found; no coverage boundary can be verified")

        all_records = records
        emitted = records[emit_start:]
        if not emitted:
            return []

        if session_start_idx is not None and session_start_idx >= emit_start:
            local_idx = session_start_idx - emit_start
            start_rec = emitted[local_idx]
            if model:
                start_rec = with_model(start_rec, model)
            if meta_updated:
                start_rec = replace(
                    start_rec,
                    session=replace(start_rec.session or session, metadata=dict(session_meta)),
                )
            emitted[local_idx] = start_rec

        exclusions = ["attachment_content_unavailable"]
        if not include_thinking:
            exclusions.append("thinking_omitted")
        exclusions.extend(f"unsupported_entry_type:{kind}" for kind in sorted(unsupported))

        metadata = asdict(session)
        metadata["model"] = model
        emitted[0] = replace(
            emitted[0],
            observation=build_observation(
                adapter_version=ADAPTER_VERSION,
                source_hash=source_hash.hexdigest(),
                records=emitted,
                all_records=all_records,
                cursor_start=since_key,
                cursor_end=cursor_end,
                range_start=range_start,
                range_end=range_end,
                parse_errors=parse_errors,
                exclusions=exclusions,
                session_metadata=metadata,
            ),
        )
        return emitted
