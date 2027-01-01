"""Conservative attribution of citations, from captured tool results and the turns outcomes name."""

from __future__ import annotations

import json
import os
import uuid
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import duckdb

from ..db import MemoryClient, sql_literal
from . import identity, ids
from .record import Record

METHOD = "captured_cite_turn_v1"
_RECALL_EVIDENCE_OPS = (
    "recall",
    "graph",
    "sources",
    "recall_events",
    "event_context",
    "memory_search",
    "memory_inspect",
)


def memory_tool_name_matches(name: Any, operation: str, server: str) -> bool:
    """Match direct MCP tool names, including omp's single-underscore sanitized format."""
    if not isinstance(name, str) or not name:
        return False
    sanitized = server.replace("-", "_")
    return name in {
        f"{server}.{operation}",
        f"{server}__{operation}",
        f"{server}___{operation}",
        f"mcp__{server}__{operation}",
        f"mcp__{server}_{operation}",
        f"mcp__{sanitized}__{operation}",
        f"mcp__{sanitized}_{operation}",
        f"tools.{server}.{operation}",
    }


def has_tool_commands(payload: Mapping[str, Any] | None) -> bool:
    """Return True if a tool_result payload carries an omp ``tool_commands`` list."""
    if not isinstance(payload, Mapping):
        return False
    return isinstance(payload.get("tool_commands"), list) or isinstance(
        payload.get("toolCommands"), list
    )


def tool_command_call_id(call_id: str | None, cmd_index: int) -> str | None:
    """Format a deterministic ``call_id`` for an omp ``toolCommands[cmd_index]`` entry."""
    if call_id is None:
        return None
    return f"{call_id}#cmd:{cmd_index}"


def indexed_executed_tool_commands(
    payload: Mapping[str, Any] | None,
) -> list[tuple[int, dict[str, Any]]]:
    """Return ``(index, entry)`` for executed entries in an omp ``tool_commands`` payload.

    Skips non-execution invocations (for example ``mode == "help"``) while preserving
    each entry's index in the full list so ``call_id#cmd:<idx>`` stays aligned across
    ``parse_omp_stream_events`` and recall accounting.
    """
    if not isinstance(payload, Mapping):
        return []
    raw = payload.get("tool_commands")
    if raw is None:
        raw = payload.get("toolCommands")
    if not isinstance(raw, list):
        return []
    executed: list[tuple[int, dict[str, Any]]] = []
    for idx, entry in enumerate(raw):
        if not isinstance(entry, Mapping):
            continue
        mode = entry.get("mode")
        if mode is not None and mode != "execute":
            continue
        executed.append((idx, dict(entry)))
    return executed


def executed_tool_commands(payload: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """Return executed entries from an omp bash ``tool_commands`` payload.

    Skips non-execution invocations (for example ``mode == "help"``).
    """
    return [entry for _, entry in indexed_executed_tool_commands(payload)]


def is_pre_dispatch_tool_command_error(cmd: Mapping[str, Any]) -> bool:
    """Return True when omp rejected CLI arguments before dispatching to MCP.

    ``omp 19.9.1`` records a non-zero ``exitCode`` with no ``inner`` object when its
    CLI wrapper rejects invalid arguments before contacting the MCP server. Entries
    extracted by ``omp_transcript.py`` record ``has_inner`` explicitly; legacy stored
    entries that omit ``has_inner`` return ``False`` so conservative
    ``missing_record`` accounting is preserved.
    """
    exit_code = cmd.get("exit_code")
    if exit_code is None:
        exit_code = cmd.get("exitCode")
    if not isinstance(exit_code, int) or isinstance(exit_code, bool) or exit_code == 0:
        return False
    if cmd.get("has_inner") is not False:
        return False
    return (
        not isinstance(cmd.get("inner"), Mapping)
        and cmd.get("mcp_server") is None
        and cmd.get("mcp_tool_name") is None
        and cmd.get("structured_content") is None
        and cmd.get("structuredContent") is None
        and cmd.get("raw_content") is None
        and cmd.get("rawContent") is None
    )


def tool_command_matches(cmd: Mapping[str, Any], operation: str, server: str) -> bool:
    """Return True if an executed omp tool command invoked ``operation`` on ``server``."""
    mode = cmd.get("mode")
    if mode is not None and mode != "execute":
        return False
    inner = cmd.get("inner")
    inner_map = inner if isinstance(inner, Mapping) else {}
    cmd_server = cmd.get("mcp_server")
    if cmd_server is None:
        cmd_server = inner_map.get("serverName")
    cmd_op = cmd.get("mcp_tool_name")
    if cmd_op is None:
        cmd_op = inner_map.get("mcpToolName")
    if isinstance(cmd_server, str) and isinstance(cmd_op, str):
        return cmd_server == server and cmd_op == operation
    if cmd_server is not None:
        return False
    return memory_tool_name_matches(cmd.get("tool"), operation, server)


def tool_command_result(cmd: Mapping[str, Any]) -> Any:
    """Extract structured (preferred) or raw content from an omp tool command entry."""
    inner = cmd.get("inner")
    inner_map = inner if isinstance(inner, Mapping) else {}
    for candidate in (
        cmd.get("structured_content"),
        cmd.get("structuredContent"),
        inner_map.get("structuredContent"),
        inner_map.get("structured_content"),
        cmd.get("raw_content"),
        cmd.get("rawContent"),
        inner_map.get("rawContent"),
        inner_map.get("raw_content"),
    ):
        if candidate is not None:
            return candidate
    return None


def _memory_tool(payload: dict[str, Any], operation: str) -> bool:
    """Require the configured MCP server identity or Corvus native tool identity."""
    if payload.get("extension") == "corvus" and payload.get("memory_op") == operation:
        return True
    server = os.environ.get("AGENT_MEMORY_MCP_SERVER_NAME", "agent-memory")
    name = payload.get("tool_name")
    if payload.get("mcp_server") == server and name == operation:
        return True
    return memory_tool_name_matches(name, operation, server)


def _result_matches_op(
    call_payload: Mapping[str, Any] | None,
    result_payload: Mapping[str, Any] | None,
    operation: str,
    server: str,
) -> bool:
    if isinstance(call_payload, dict) and _memory_tool(call_payload, operation):
        return True
    return isinstance(result_payload, Mapping) and (
        result_payload.get("mcp_server") == server
        and result_payload.get("mcp_tool_name") == operation
    )


def _uuid(value: Any) -> str | None:
    try:
        return str(uuid.UUID(str(value)))
    except (ValueError, TypeError):
        return None


def _result_id(value: Any, field: str) -> str | None:
    """Decode structured MCP results or their captured text envelope."""
    if isinstance(value, str):
        try:
            return _result_id(json.loads(value), field)
        except (ValueError, TypeError):
            return None
    if isinstance(value, list):
        candidates = {_result_id(part, field) for part in value} - {None}
        return candidates.pop() if len(candidates) == 1 else None
    if not isinstance(value, dict):
        return None
    if result := _uuid(value.get(field)):
        return result
    for key in ("structuredContent", "structured_content", "content", "text"):
        if result := _result_id(value.get(key), field):
            return result
    return None


def evidence_from_records(records: Sequence[Record]) -> list[dict[str, Any]]:
    """Require a named complete turn and unique reply, never timestamp adjacency."""
    calls = {r.source_key: r for r in records if r.kind == "tool_call"}
    complete_turns = {
        str(attr["turn_id"])
        for rec in records
        if (attr := rec.attribution or {}).get("turn_id") and attr.get("turn_complete")
    }
    replies: dict[str, list[Record]] = defaultdict(list)
    for rec in records:
        attr = rec.attribution or {}
        turn = attr.get("turn_id")
        if (
            turn
            and rec.kind == "assistant_msg"
            and (rec.payload or {}).get("part") != "thinking"
            and not attr.get("has_tool_calls")
        ):
            replies[str(turn)].append(rec)
    evidence = []
    server = os.environ.get("AGENT_MEMORY_MCP_SERVER_NAME", "agent-memory")
    captured_retrievals: dict[str, list[dict[str, str]]] = defaultdict(list)
    for rec in records:
        if rec.kind != "tool_result" or not (call := calls.get(rec.parent_key or "")):
            continue
        turn = str((call.attribution or {}).get("turn_id") or "")
        result_event_id = ids.event_id(
            rec.agent_id, rec.harness_session_id, rec.kind, rec.source_key
        )
        if has_tool_commands(rec.payload):
            if not turn:
                continue
            for cmd in executed_tool_commands(rec.payload):
                if is_pre_dispatch_tool_command_error(cmd):
                    continue
                if any(tool_command_matches(cmd, op, server) for op in _RECALL_EVIDENCE_OPS) and (
                    retrieval_id := _result_id(tool_command_result(cmd), "retrieval_id")
                ):
                    captured_retrievals[turn].append(
                        {
                            "retrieval_id": retrieval_id,
                            "result_event_id": result_event_id,
                        }
                    )
            continue
        if (
            turn
            and any(
                _result_matches_op(call.payload, rec.payload, op, server)
                for op in _RECALL_EVIDENCE_OPS
            )
            and (retrieval_id := _result_id(rec.content, "retrieval_id"))
        ):
            captured_retrievals[turn].append(
                {
                    "retrieval_id": retrieval_id,
                    "result_event_id": result_event_id,
                }
            )
    for rec in records:
        if rec.kind != "tool_result" or not (call := calls.get(rec.parent_key or "")):
            continue
        attr = call.attribution or {}
        turn = str(attr.get("turn_id") or "")
        if not turn or turn not in complete_turns:
            continue
        call_event_id = ids.event_id(
            call.agent_id, call.harness_session_id, call.kind, call.source_key
        )
        result_event_id = ids.event_id(
            rec.agent_id, rec.harness_session_id, rec.kind, rec.source_key
        )
        reply_event_ids = [
            ids.event_id(r.agent_id, r.harness_session_id, r.kind, r.source_key)
            for r in replies.get(turn, [])
        ]
        if has_tool_commands(rec.payload):
            for cmd in executed_tool_commands(rec.payload):
                if is_pre_dispatch_tool_command_error(cmd):
                    continue
                if not tool_command_matches(cmd, "cite", server):
                    continue
                placeholder = _result_id(tool_command_result(cmd), "answer_event_id")
                if not placeholder:
                    continue
                supplied = cmd.get("args")
                if isinstance(supplied, dict) and supplied.get("answer_event_id"):
                    continue
                evidence.append(
                    {
                        "placeholder_event_id": placeholder,
                        "call_event_id": call_event_id,
                        "result_event_id": result_event_id,
                        "reply_event_ids": reply_event_ids,
                        "turn_id": turn,
                        "method": METHOD,
                        "captured_retrievals": captured_retrievals.get(turn, []),
                    }
                )
            continue
        if not _result_matches_op(call.payload, rec.payload, "cite", server):
            continue
        placeholder = _result_id(rec.content, "answer_event_id")
        if not placeholder:
            continue
        # A reply the agent named itself is already linked by cite. Do not reinterpret it.
        supplied = (call.payload or {}).get("tool_input") or {}
        if isinstance(supplied, dict) and supplied.get("answer_event_id"):
            continue
        evidence.append(
            {
                "placeholder_event_id": placeholder,
                "call_event_id": call_event_id,
                "result_event_id": result_event_id,
                "reply_event_ids": reply_event_ids,
                "turn_id": turn,
                "method": METHOD,
                "captured_retrievals": captured_retrievals.get(turn, []),
            }
        )
    return evidence


def reconcile_answers(
    client: MemoryClient,
    session_ids: Sequence[str],
    *,
    placeholder_event_ids: Sequence[str] = (),
) -> int:
    """Append or correct bindings from persisted evidence; safe to repeat after failure."""
    total = 0
    sessions = set(session_ids)
    # A cite may arrive after its transcript in a separate MCP session.
    placeholders = sorted(
        {value for mid in placeholder_event_ids if (value := _uuid(mid)) is not None}
    )
    for start in range(0, len(placeholders), 500):
        literals = ", ".join(sql_literal(mid) for mid in placeholders[start : start + 500])
        _, rows = client.query(
            "SELECT DISTINCT o.session_id::VARCHAR FROM capture_observations o, "
            "json_each(o.attribution_evidence::JSON) item "
            f"WHERE item.value->>'placeholder_event_id' IN ({literals})"
        )
        sessions.update(str(row[0]) for row in rows)
    for sid in sorted(sessions):
        for attempt in range(2):
            try:
                total += _reconcile_explicit(client, sid)
                total += _reconcile_session(client, sid)
                break
            except duckdb.ConstraintException:
                if attempt:
                    raise
    return total


# A placeholder as `cite` writes it, told by typed columns: an assistant message with no
# content, linked in the insert that wrote it. Binding runs after every write, and reading
# `payload` costs many times what a typed column does for the same rows, so these columns
# choose the few events whose payload is then read.
_UNBOUND_SQL = (
    "SELECT DISTINCT cl.answer_event_id::VARCHAR FROM context_links cl "
    "JOIN events e ON e.event_id = cl.answer_event_id "
    "WHERE e.kind = 'assistant_msg' AND e.content IS NULL AND NOT EXISTS "
    "(SELECT 1 FROM answer_bindings b WHERE b.placeholder_event_id = cl.answer_event_id)"
)
LOOKUP_IDS = 500


def _looked_up(
    client: MemoryClient, event_ids: Iterable[str]
) -> dict[str, tuple[str, bool, str, str | None]]:
    """Each event's kind, whether it is a placeholder, its session, and the reply it names."""
    found: dict[str, tuple[str, bool, str, str | None]] = {}
    ordered = sorted(set(event_ids))
    for start in range(0, len(ordered), LOOKUP_IDS):
        literals = ", ".join(sql_literal(mid) for mid in ordered[start : start + LOOKUP_IDS])
        # The ids are the whole condition. Beside a long list, a second condition on a
        # column makes DuckDB 2.0.0 scan the table instead of using the primary key.
        _, rows = client.query(
            "SELECT event_id::VARCHAR, kind, "
            "coalesce(try_cast(payload.placeholder AS BOOLEAN), false), session_id::VARCHAR, "
            "try_cast(payload.explicit_answer_event_id AS UUID)::VARCHAR "
            f"FROM events WHERE event_id IN ({literals})"
        )
        for mid, kind, placeholder, event_sid, named in rows:
            found[str(mid)] = (
                str(kind),
                bool(placeholder),
                str(event_sid),
                str(named) if named else None,
            )
    return found


def _reconcile_explicit(client: MemoryClient, sid: str) -> int:
    """Bind each placeholder to the reply its citation named, once the ledger holds that
    reply and either of the two is in this session."""
    _, unbound = client.query(_UNBOUND_SQL)
    named = {
        mid: (event_sid, reply)
        for mid, (kind, placeholder, event_sid, reply) in _looked_up(
            client, (str(row[0]) for row in unbound)
        ).items()
        if kind == "assistant_msg" and placeholder and reply
    }
    replies = {
        mid: event_sid
        for mid, (kind, placeholder, event_sid, _) in _looked_up(
            client, (reply for _, reply in named.values())
        ).items()
        if kind == "assistant_msg" and not placeholder
    }
    session = _uuid(sid) or sid
    rows = sorted(
        (placeholder, reply, placeholder_sid)
        for placeholder, (placeholder_sid, reply) in named.items()
        if reply in replies and session in (placeholder_sid, replies[reply])
    )
    if rows:
        client.insert(
            {
                "answer_bindings": [
                    {
                        "binding_id": identity.binding_id(placeholder),
                        "placeholder_event_id": placeholder,
                        "root_placeholder_id": placeholder,
                        "answer_event_id": answer,
                        "evidence": {
                            "explicit_answer_event_id": answer,
                            "placeholder_session_id": placeholder_sid,
                        },
                        "resolution_method": "explicit_answer_id_v1",
                        "reason_code": "explicit_answer_id",
                    }
                    for placeholder, answer, placeholder_sid in rows
                ]
            }
        )
    return len(rows)


def _reconcile_session(client: MemoryClient, sid: str) -> int:
    _, observations = client.query(
        "SELECT observation_id::VARCHAR, attribution_evidence::JSON::VARCHAR "
        f"FROM capture_observations WHERE session_id = {sql_literal(sid)} "
        "AND json_array_length(attribution_evidence::JSON) > 0"
    )
    evidence: dict[str, list[dict[str, Any]]] = defaultdict(list)
    wanted: set[str] = set()
    for oid, raw in observations:
        for item in json.loads(raw or "[]"):
            placeholder = _uuid(item.get("placeholder_event_id"))
            if not placeholder:
                continue
            evidence[placeholder].append({"observation_id": oid, **item})
            wanted.add(placeholder)
            wanted.update(
                value
                for key in ("call_event_id", "result_event_id")
                if (value := _uuid(item.get(key)))
            )
            wanted.update(value for mid in item.get("reply_event_ids", []) if (value := _uuid(mid)))
            wanted.update(
                value
                for retrieval in item.get("captured_retrievals", [])
                if (value := _uuid(retrieval.get("result_event_id")))
            )
    if not wanted:
        return 0
    events: dict[str, tuple[str, bool]] = {}
    placeholder_sessions: dict[str, str] = {}
    cite_calls: set[str] = set()
    cite_results: set[str] = set()
    server = os.environ.get("AGENT_MEMORY_MCP_SERVER_NAME", "agent-memory")
    ordered = sorted(wanted)
    for start in range(0, len(ordered), 500):
        literals = ", ".join(sql_literal(mid) for mid in ordered[start : start + 500])
        placeholder_literals = ", ".join(
            sql_literal(mid) for mid in ordered[start : start + 500] if mid in evidence
        )
        scope = f"session_id = {sql_literal(sid)}"
        if placeholder_literals:
            scope += (
                f" OR (event_id IN ({placeholder_literals}) AND kind = 'assistant_msg' "
                "AND coalesce(try_cast(payload.placeholder AS BOOLEAN), false))"
            )
        _, rows = client.query(
            "SELECT event_id::VARCHAR, kind, "
            "coalesce(try_cast(payload.placeholder AS BOOLEAN), false), payload::JSON::VARCHAR, "
            "session_id::VARCHAR "
            f"FROM events WHERE ({scope}) AND event_id IN ({literals})"
        )
        for mid, kind, placeholder, raw, event_sid in rows:
            events[str(mid)] = (str(kind), bool(placeholder))
            if kind == "assistant_msg" and placeholder:
                placeholder_sessions[str(mid)] = str(event_sid)
            if kind == "tool_call" and _memory_tool(json.loads(raw or "{}"), "cite"):
                cite_calls.add(str(mid))
            elif kind == "tool_result":
                res_payload = json.loads(raw or "{}")
                if (
                    res_payload.get("mcp_server") == server
                    and res_payload.get("mcp_tool_name") == "cite"
                ) or any(
                    not is_pre_dispatch_tool_command_error(cmd)
                    and tool_command_matches(cmd, "cite", server)
                    for cmd in executed_tool_commands(res_payload)
                ):
                    cite_results.add(str(mid))
    inserts = []
    for placeholder, items in evidence.items():
        if events.get(placeholder) != ("assistant_msg", True):
            continue
        candidates: set[str] = set()
        usable: list[dict[str, Any]] = []
        for item in items:
            if (
                events.get(item["call_event_id"], (None,))[0] != "tool_call"
                or events.get(item["result_event_id"], (None,))[0] != "tool_result"
                or (
                    item["call_event_id"] not in cite_calls
                    and item["result_event_id"] not in cite_results
                )
            ):
                continue
            # Missing imported candidates cannot turn an ambiguous turn into a unique one.
            candidates.update(item.get("reply_event_ids", []))
            usable.append({**item, "placeholder_session_id": placeholder_sessions[placeholder]})
        if not usable:
            continue
        answer = next(iter(candidates)) if len(candidates) == 1 else None
        reason = "unique_captured_turn" if answer else "ambiguous_captured_turn"
        if answer and events.get(answer) != ("assistant_msg", False):
            answer = None
            reason = "reply_not_imported"
        captured = sorted(
            {
                retrieval["retrieval_id"]
                for item in usable
                for retrieval in item.get("captured_retrievals", [])
                if events.get(retrieval["result_event_id"], (None,))[0] == "tool_result"
            }
        )
        _, old = client.query(
            "SELECT binding_id::VARCHAR, answer_event_id::VARCHAR, reason_code, "
            "captured_retrieval_ids::VARCHAR[] "
            "FROM effective_answer_bindings "
            f"WHERE placeholder_event_id = {sql_literal(placeholder)}"
        )
        if old and (old[0][1], old[0][2], old[0][3]) == (answer, reason, captured):
            continue
        previous = str(old[0][0]) if old else None
        # A deterministic root and unique correction parent settle concurrent reconciliation.
        binding_id = identity.binding_id(placeholder, previous)
        inserts.append(
            {
                "binding_id": binding_id,
                "placeholder_event_id": placeholder,
                "answer_event_id": answer,
                "supersedes_binding_id": previous,
                "root_placeholder_id": placeholder if previous is None else None,
                "evidence": usable,
                "resolution_method": METHOD,
                "reason_code": reason,
                "captured_retrieval_ids": captured,
            }
        )
    if inserts:
        client.insert({"answer_bindings": inserts})
    return len(inserts)
