"""Identity regressions through hooks, transcript import, spool replay, and MCP."""

from __future__ import annotations

import io
import json
import sys
from collections import deque
from dataclasses import replace

import duckdb
import pytest

from agent_memory.adapters.droid import DroidAdapter
from agent_memory.capture import identity, ids
from agent_memory.capture.pipeline import deliver
from agent_memory.cli import main
from agent_memory.db import sql_literal
from agent_memory.mcp_server import MemoryTools
from tests.conftest import FIXTURES
from tests.support import QueuedIdClient, new_id
from tests.test_adapters import said, seen_by, write


def transcript(tmp_path, retrieval=None, placeholder=None):
    path = tmp_path / f"{tmp_path.name}.jsonl"
    text = (FIXTURES / "droid_identity.jsonl").read_text()
    path.write_text(
        text.replace("@RETRIEVAL_ID@", retrieval or new_id()).replace(
            "@PLACEHOLDER_ID@", placeholder or new_id()
        )
    )
    return path


def run(cfg, *args):
    return main(["--home", str(cfg.home), "--port", str(cfg.port), *args])


def droid_hook(path, event, **fields):
    """A hook payload with the fields Droid sends on every event."""
    return {
        "session_id": path.stem,
        "transcript_path": str(path),
        "cwd": "/synthetic/identity",
        "permission_mode": "auto-high",
        "hook_event_name": event,
        **fields,
    }


def test_droid_hook_import_and_replay_deduplicate_events(
    live_cfg, live_client, tmp_path, monkeypatch
):
    # Prompt hook + transcript import + spool replay produce one user_msg.
    prompt_dir = tmp_path / "prompt-dedupe"
    prompt_dir.mkdir()
    prompt_path = transcript(prompt_dir)
    prompt_payload = {
        "session_id": prompt_path.stem,
        "hook_event_name": "UserPromptSubmit",
        "message_id": "prompt-1",
        "prompt": "What do we know?",
    }
    with monkeypatch.context() as mp:
        mp.setattr(sys, "stdin", io.StringIO(json.dumps(prompt_payload)))
        assert run(live_cfg, "event", "--harness", "droid") == 0
    prompt_records = DroidAdapter().from_hook(prompt_payload)
    assert run(live_cfg, "ingest", "--harness", "droid", "--transcript", str(prompt_path)) == 0
    assert deliver(live_cfg, prompt_records, spool_only=True).spooled
    assert run(live_cfg, "ingest", "--spool") == 0
    prompt_sid = ids.session_id("factory-droid", prompt_path.stem)
    assert live_client.query(
        f"SELECT count(*) FROM events WHERE session_id = {sql_literal(prompt_sid)} "
        "AND kind = 'user_msg'"
    )[1] == [(1,)]

    # PostToolUse hook + transcript import + spool replay keep exact tool_call/tool_result counts.
    tool_dir = tmp_path / "tool-dedupe"
    tool_dir.mkdir()
    tool_path = transcript(tool_dir)
    # What Droid sends after a tool call. Nothing in it names the call.
    tool_payload = droid_hook(
        tool_path,
        "PostToolUse",
        tool_name="agent-memory__recall",
        tool_input={"query": "synthetic"},
        tool_response=[{"type": "text", "text": "synthetic"}],
    )
    with monkeypatch.context() as mp:
        mp.setattr(sys, "stdin", io.StringIO(json.dumps(tool_payload)))
        assert run(live_cfg, "event", "--harness", "droid") == 0
    assert run(live_cfg, "ingest", "--harness", "droid", "--transcript", str(tool_path)) == 0
    # A replay of what the import wrote finds the same events.
    assert deliver(live_cfg, DroidAdapter().from_transcript(tool_path), spool_only=True).spooled
    assert run(live_cfg, "ingest", "--spool") == 0
    tool_sid = ids.session_id("factory-droid", tool_path.stem)
    assert live_client.query(
        f"SELECT kind, count(*) FROM events WHERE session_id = {sql_literal(tool_sid)} "
        "AND kind IN ('tool_call', 'tool_result') GROUP BY kind ORDER BY kind"
    )[1] == [("tool_call", 2), ("tool_result", 2)]
    call = ids.event_id("factory-droid", tool_path.stem, "tool_call", "recall-call")
    result = ids.event_id("factory-droid", tool_path.stem, "tool_result", "recall-call")
    assert live_client.query(
        "SELECT kind, parent_event_id::VARCHAR FROM events "
        f"WHERE event_id IN ({sql_literal(call)}, {sql_literal(result)}) ORDER BY kind"
    )[1] == [("tool_call", None), ("tool_result", call)]

    # PreCompact hook note + transcript compaction stay distinct and count one compaction.
    compact_path = tmp_path / "compact-dedupe.jsonl"
    compact_path.write_bytes((FIXTURES / "droid_session.jsonl").read_bytes())
    # Droid's hook names the message the compaction follows, not the compaction.
    compact_payload = droid_hook(
        compact_path, "PreCompact", message_id="msg-a2", trigger="auto", estimated_tokens=900
    )
    with monkeypatch.context() as mp:
        mp.setattr(sys, "stdin", io.StringIO(json.dumps(compact_payload)))
        assert run(live_cfg, "event", "--harness", "droid") == 0
    run(live_cfg, "ingest", "--harness", "droid", "--transcript", str(compact_path))
    compact_sid = ids.session_id("factory-droid", compact_path.stem)
    assert live_client.query(
        f"SELECT compactions FROM session_summary WHERE session_id = {sql_literal(compact_sid)}"
    )[1] == [(1,)]
    assert live_client.query(
        "SELECT kind, json_extract_string(payload::JSON, '$.trigger') FROM events "
        f"WHERE session_id = {sql_literal(compact_sid)} "
        "AND json_extract_string(payload::JSON, '$.hook') = 'PreCompact'"
    )[1] == [("note", "auto")]


def test_droid_session_start_startup_resume_and_clear_deduplication(
    live_cfg, live_client, tmp_path, monkeypatch
):
    path = tmp_path / "start-resume.jsonl"
    # Droid names a session's start by the session's own id: in the hook's session_id and
    # in the first entry of the transcript, which is on disk before the hook runs.
    entries = [
        {"type": "session_start", "id": path.stem, "timestamp": "2026-01-01T00:00:00Z"},
        {
            "type": "message",
            "id": "reply",
            "timestamp": "2026-01-01T00:01:00Z",
            "message": {"role": "assistant", "content": "Synthetic reply."},
        },
    ]
    path.write_text("\n".join(json.dumps(entry) for entry in entries) + "\n")
    sid = ids.session_id("factory-droid", path.stem)

    def starts():
        return live_client.query(
            f"SELECT count(*) FROM events WHERE session_id = {sql_literal(sid)} "
            "AND kind = 'session_start'"
        )[1]

    with monkeypatch.context() as mp:
        mp.setattr(
            sys,
            "stdin",
            io.StringIO(json.dumps(droid_hook(path, "SessionStart", source="startup"))),
        )
        assert run(live_cfg, "event", "--harness", "droid") == 0
    assert run(live_cfg, "ingest", "--harness", "droid", "--transcript", str(path)) == 0
    assert starts() == [(1,)]
    # Coming back to the session is something else that happened, once however often the
    # harness says so before anything new is said.
    resumed = droid_hook(path, "SessionStart", source="resume", message_id="reply")
    for _ in range(2):
        with monkeypatch.context() as mp:
            mp.setattr(sys, "stdin", io.StringIO(json.dumps(resumed)))
            assert run(live_cfg, "event", "--harness", "droid") == 0
    assert starts() == [(2,)]

    # What Droid in a terminal sent at the start of the session `/clear` began: the session
    # that was cleared, and no message. The new transcript opens with an untimed entry.
    clear_path = tmp_path / "clear-start.jsonl"
    clear_entries = [
        {
            "type": "session_start",
            "id": clear_path.stem,
            "version": 2,
            "cwd": "/synthetic/identity",
        },
        {
            "type": "message",
            "id": "prompt",
            "timestamp": "2026-01-01T00:00:00Z",
            "message": {"role": "user", "content": "Synthetic prompt."},
        },
    ]
    clear_path.write_text("\n".join(json.dumps(entry) for entry in clear_entries) + "\n")
    clear_payload = droid_hook(
        clear_path,
        "SessionStart",
        source="clear",
        previous_session_id="synthetic-cleared-session",
        CLAUDE_ENV_FILE="/synthetic/session-env.sh",
    )
    with monkeypatch.context() as mp:
        mp.setattr(sys, "stdin", io.StringIO(json.dumps(clear_payload)))
        assert run(live_cfg, "event", "--harness", "droid") == 0
    assert run(live_cfg, "ingest", "--harness", "droid", "--transcript", str(clear_path)) == 0
    clear_sid = ids.session_id("factory-droid", clear_path.stem)
    # One start: the hook's, which alone names the session that was cleared.
    assert live_client.query(
        "SELECT json_extract_string(payload::JSON, '$.previous_session_id') FROM events "
        f"WHERE session_id = {sql_literal(clear_sid)} AND kind = 'session_start'"
    )[1] == [("synthetic-cleared-session",)]


@pytest.mark.parametrize("import_first", [False, True])
def test_own_mcp_session_binds_captured_reply_and_cleans_audit(
    live_cfg, live_client, tmp_path, monkeypatch, capsys, import_first
):
    monkeypatch.delenv("AGENT_MEMORY_SESSION", raising=False)
    queued_ids: deque[str] = deque()
    tools = MemoryTools(
        live_cfg, "factory-droid", client_factory=QueuedIdClient.with_queue(queued_ids)
    )
    try:
        kept = tools.remember("Synthetic identity fact", "fact")
        recalled = tools.recall("synthetic")
        placeholder = new_id()
        path = transcript(tmp_path, recalled["retrieval_id"], placeholder)
        if import_first:
            assert run(live_cfg, "ingest", "--harness", "droid", "--transcript", str(path)) == 0
        queued_ids.append(placeholder)
        cited = tools.cite(recalled["retrieval_id"], [kept["memory_id"]])
        assert not cited["degraded"], cited
        assert cited["answer_event_id"] == placeholder
        if import_first:
            assert live_client.query(
                "SELECT reason_code FROM effective_answer_bindings "
                f"WHERE placeholder_event_id = {sql_literal(placeholder)}"
            )[1] == [("unique_captured_turn",)]
        assert run(live_cfg, "ingest", "--harness", "droid", "--transcript", str(path)) == 0
        answer = ids.event_id("factory-droid", path.stem, "assistant_msg", "reply")
        rows = live_client.query(
            "SELECT answer_event_id::VARCHAR, reason_code, evidence::JSON::VARCHAR "
            "FROM effective_answer_bindings "
            f"WHERE placeholder_event_id = {sql_literal(placeholder)}"
        )[1]
        assert len(rows) == 1
        assert rows[0][:2] == (answer, "unique_captured_turn")
        assert json.loads(rows[0][2])[0]["placeholder_session_id"] == tools.session_id
        assert live_client.query(
            "SELECT DISTINCT captured_in_context, declared_used FROM why_answer "
            f"WHERE answer_event_id = {sql_literal(answer)} AND via = 'retrieval' "
            f"AND retrieval_id = {sql_literal(recalled['retrieval_id'])}"
        )[1] == [(True, True)]
        capsys.readouterr()
        assert run(live_cfg, "audit", "check", "--json") in (0, 1)
        report = json.loads(capsys.readouterr().out)
        assert not any(
            f["code"] in {"cite_placeholder_unresolved", "answer_binding_invalid"}
            and f["entity_id"] == placeholder
            for f in report["findings"]
        )
        assert not any(
            f["code"] == "retrieval_missing_attribution"
            and f["entity_id"] == recalled["retrieval_id"]
            for f in report["findings"]
        )
    finally:
        tools.close()


def test_a_notice_imported_as_a_message_keeps_that_event_beside_its_note(
    live_cfg, live_client, tmp_path
):
    # An import named `droid_transcript_v3` or earlier wrote a notice only the user saw as
    # a `user_msg`. An event's kind is part of its id and no event is rewritten, so reading
    # the whole transcript again adds the note and leaves the message where it was.
    limit = "Usage limit reached."
    path = tmp_path / f"{tmp_path.name}.jsonl"
    entries = [
        {"type": "session_start", "id": path.stem, "timestamp": "2026-11-13T10:00:00Z"},
        said("p1", "user", "Run it.", "2026-11-13T10:00:01Z"),
        seen_by(said("n1", "user", limit, "2026-11-13T10:00:02Z"), "user_only"),
    ]
    records = DroidAdapter().from_transcript(write(path, entries))
    earlier = [
        replace(r, kind="user_msg", source_key=identity.prompt_key(r.source_key, r.ts))
        if r.kind == "note"
        else r
        for r in records
    ]
    earlier[0] = replace(
        earlier[0],
        observation={**(records[0].observation or {}), "adapter_version": "droid_transcript_v3"},
    )
    first = deliver(live_cfg, earlier).written
    assert first is not None
    again = deliver(live_cfg, records).written
    assert again is not None
    assert (first.events, again.events) == (3, 1)
    sid = ids.session_id("factory-droid", path.stem)
    assert live_client.query(
        "SELECT kind FROM events "
        f"WHERE session_id = {sql_literal(sid)} AND content = {sql_literal(limit)} ORDER BY kind"
    )[1] == [("note",), ("user_msg",)]


def test_identity_builders_and_unkeyed_hook_prompt():
    import uuid
    from datetime import UTC, datetime

    from agent_memory.capture.observations import fingerprint

    record = DroidAdapter().from_hook(
        {"session_id": "unkeyed", "hook_event_name": "UserPromptSubmit", "prompt": "hi"}
    )[0]
    assert record.source_key == f"prompt:unkeyed:{record.ts.isoformat()}"
    assert record.payload is not None
    assert record.payload["dedupe"] == "unkeyed"

    ts = datetime(2026, 11, 9, tzinfo=UTC)
    assert identity.prompt_key("message-1", ts) == "message-1"
    assert identity.reply_key("message-1") == "message-1"
    assert identity.notice_key("message-1") == "message-1"
    assert identity.thinking_key("message-1") == "message-1#thinking"
    assert identity.tool_call_key("tool-1") == "tool-1"
    assert identity.tool_result_key("tool-1") == "tool-1"
    assert identity.session_start_key("session-1") == "session-1"
    assert identity.session_marker_key("SessionStart", "resume", "m1") == "SessionStart:resume:m1"
    assert identity.session_marker_key("SessionEnd", None, "m1") == "SessionEnd:m1"
    assert identity.note_key("Notification", "m1") == "Notification:m1"
    for previous in (None, "prior-binding"):
        expected = str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                "agent-memory/answer-binding/" + fingerprint(["placeholder", previous]),
            )
        )
        assert identity.binding_id("placeholder", previous) == expected


@pytest.mark.parametrize("value", [None, "", "harness-session"])
def test_mcp_session_identity_and_metadata(live_cfg, live_client, monkeypatch, value):
    if value is None:
        monkeypatch.delenv("AGENT_MEMORY_SESSION", raising=False)
    else:
        monkeypatch.setenv("AGENT_MEMORY_SESSION", value)
    tools = MemoryTools(live_cfg, "factory-droid")
    try:
        assert tools.own_session is (not bool(value))
        if value:
            assert tools.harness_session_id == value
        else:
            assert tools.harness_session_id.startswith("mcp-")
        tools.status()
        metadata = live_client.query(
            "SELECT metadata::JSON::VARCHAR FROM sessions "
            f"WHERE session_id = {sql_literal(tools.session_id)}"
        )[1]
        assert json.loads(metadata[0][0]) == {
            "via": "mem-mcp",
            "own_session": not bool(value),
            "session_link": "env" if value else "own",
        }
    finally:
        tools.close()


def test_cross_session_binding_explicit_allowed_transcript_blocked(
    live_cfg, live_client, tmp_path, monkeypatch
):
    monkeypatch.delenv("AGENT_MEMORY_SESSION", raising=False)

    explicit_dir = tmp_path / "explicit-cross"
    explicit_dir.mkdir()
    explicit_tools = MemoryTools(live_cfg, "factory-droid")
    try:
        recalled = explicit_tools.recall("synthetic")
        path = transcript(explicit_dir, recalled["retrieval_id"])
        actual = ids.event_id("factory-droid", path.stem, "assistant_msg", "reply")
        cited = explicit_tools.cite(recalled["retrieval_id"], answer_event_id=actual)
        assert not cited["degraded"], cited
        placeholder = cited["placeholder_event_id"]
        assert run(live_cfg, "ingest", "--harness", "droid", "--transcript", str(path)) == 0
        row = live_client.query(
            "SELECT answer_event_id::VARCHAR, reason_code, evidence::JSON::VARCHAR "
            "FROM effective_answer_bindings "
            f"WHERE placeholder_event_id = {sql_literal(placeholder)}"
        )[1][0]
        assert row[:2] == (actual, "explicit_answer_id")
        assert json.loads(row[2])["placeholder_session_id"] == explicit_tools.session_id
    finally:
        explicit_tools.close()

    foreign_dir = tmp_path / "foreign-blocked"
    foreign_dir.mkdir()
    blocked_tools = MemoryTools(live_cfg, "factory-droid")
    try:
        recalled_b = blocked_tools.recall("synthetic")
        placeholder_b = blocked_tools.cite(recalled_b["retrieval_id"])["answer_event_id"]
        foreign = foreign_dir / "foreign-reply.jsonl"
        foreign.write_text(
            json.dumps(
                {
                    "type": "message",
                    "id": "foreign",
                    "timestamp": "2026-11-09T10:00:06Z",
                    "message": {"role": "assistant", "content": "Unrelated reply"},
                }
            )
            + "\n"
        )
        assert deliver(live_cfg, DroidAdapter().from_transcript(foreign), deadline=10).written
        foreign_id = ids.event_id("factory-droid", foreign.stem, "assistant_msg", "foreign")
        path_b = transcript(foreign_dir, recalled_b["retrieval_id"], placeholder_b)
        records = DroidAdapter().from_transcript(path_b)
        observation = records[0].observation
        assert observation is not None
        evidence = observation["attribution_evidence"]
        assert len(evidence) == 1
        records[0] = replace(
            records[0],
            observation={
                **observation,
                "attribution_evidence": [{**evidence[0], "reply_event_ids": [foreign_id]}],
            },
        )
        assert deliver(live_cfg, records, deadline=10).written
        assert live_client.query(
            "SELECT answer_event_id, reason_code FROM effective_answer_bindings "
            f"WHERE placeholder_event_id = {sql_literal(placeholder_b)}"
        )[1] == [(None, "reply_not_imported")]
    finally:
        blocked_tools.close()


def test_forward_binding_migration_preserves_history_and_guards(tmp_path):
    from datetime import UTC, datetime

    from agent_memory import db
    from agent_memory.config import Config
    from agent_memory.smoke import free_port
    from tests.support import insert_rows, seed_migrations_through

    cfg = Config(home=tmp_path / "legacy", port=free_port())
    cfg.home.mkdir(parents=True, exist_ok=True)
    first, second = new_id(), new_id()
    placeholder, later_placeholder, unused_placeholder, local_reply, remote_reply, note = [
        new_id() for _ in range(6)
    ]
    now = datetime.now(UTC)
    with db.open_direct(cfg.db_path) as con:
        seed_migrations_through(con, 4)
        insert_rows(
            con,
            {
                "sessions": [
                    {
                        "session_id": sid,
                        "agent_id": "human",
                        "capture_completeness": "partial",
                        "started_at": now,
                    }
                    for sid in (first, second)
                ],
                "events": [
                    {
                        "event_id": eid,
                        "session_id": sid,
                        "kind": kind,
                        "seq": seq,
                        "ts": now,
                        "payload": {"placeholder": True} if is_placeholder else {},
                    }
                    for seq, (eid, sid, kind, is_placeholder) in enumerate(
                        [
                            (placeholder, first, "assistant_msg", True),
                            (later_placeholder, first, "assistant_msg", True),
                            (unused_placeholder, first, "assistant_msg", True),
                            (local_reply, first, "assistant_msg", False),
                            (remote_reply, second, "assistant_msg", False),
                            (note, second, "note", False),
                        ]
                    )
                ],
                "answer_bindings": [
                    {
                        "binding_id": identity.binding_id(placeholder),
                        "placeholder_event_id": placeholder,
                        "root_placeholder_id": placeholder,
                        "answer_event_id": local_reply,
                        "evidence": {"synthetic": True},
                        "resolution_method": "synthetic",
                        "reason_code": "synthetic",
                    }
                ],
            },
        )
        before = con.execute("SELECT t::VARCHAR FROM events t ORDER BY event_id").fetchall()
        old_binding = con.execute("SELECT t::VARCHAR FROM answer_bindings t").fetchall()
    assert run(cfg, "init") == 0
    assert run(cfg, "init") == 0
    with db.open_direct(cfg.db_path) as con:
        assert con.execute("SELECT t::VARCHAR FROM events t ORDER BY event_id").fetchall() == before
        assert con.execute("SELECT t::VARCHAR FROM answer_bindings t").fetchall() == old_binding

        def bind(source, target):
            insert_rows(
                con,
                {
                    "answer_bindings": [
                        {
                            "binding_id": identity.binding_id(source),
                            "placeholder_event_id": source,
                            "root_placeholder_id": source,
                            "answer_event_id": target,
                            "evidence": {"synthetic": True},
                            "resolution_method": "synthetic",
                            "reason_code": "synthetic",
                        }
                    ]
                },
            )

        bind(later_placeholder, remote_reply)
        with pytest.raises(duckdb.Error, match="invalid answer binding"):
            bind(local_reply, remote_reply)
        with pytest.raises(duckdb.Error, match="invalid answer binding"):
            bind(unused_placeholder, note)
        with pytest.raises(duckdb.Error, match="append-only"):
            con.execute("UPDATE answer_bindings SET reason_code = 'changed'")
        with pytest.raises(duckdb.Error, match="append-only"):
            con.execute("DELETE FROM answer_bindings")
        assert con.execute("SELECT count(*) FROM answer_bindings").fetchone() == (2,)
