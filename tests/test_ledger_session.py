"""One shape for a session and an event, whoever writes them: the capture writer, the MCP
tools, `mem graph`, and admission."""

from __future__ import annotations

import json

import pytest

from agent_memory.capture import blobs
from agent_memory.capture.pipeline import deliver, make_redactor, replay_spool
from agent_memory.capture.record import Record, SessionInfo, now
from agent_memory.capture.session import LedgerSession, Observed, UnknownAgent
from agent_memory.cli import main
from agent_memory.db import MemoryClient, MemoryServer, sql_literal
from agent_memory.mcp_server import MemoryTools


def q(client, sql):
    return client.query(sql)[1]


def session_shape(client, session_id):
    [row] = q(
        client,
        "SELECT agent_id, scope, project, cwd, capture_completeness, metadata::JSON::VARCHAR "
        f"FROM sessions WHERE session_id = {sql_literal(session_id)}",
    )
    return (*row[:5], json.loads(row[5]) if row[5] else None)


def observations(client, session_id):
    return [
        (mode, adapter, json.loads(exclusions))
        for mode, adapter, exclusions in q(
            client,
            "SELECT source_mode, adapter_version, exclusions::JSON::VARCHAR "
            f"FROM capture_observations WHERE session_id = {sql_literal(session_id)} "
            "ORDER BY recorded_at",
        )
    ]


def write_events(client, session_id):
    return q(
        client,
        "SELECT role, length(content), content_hash, content_bytes, truncated, blob_ref, "
        f"token_estimate FROM events WHERE session_id = {sql_literal(session_id)} "
        "AND kind = 'memory_write' ORDER BY ts",
    )


def test_a_session_another_writer_opens_first_does_not_fail_the_write(live_cfg, live_client):
    """A hook of the same harness session can commit the session row between the tool's
    read and its insert. The write used to fail with a duplicate key and was not queued."""
    raced: list[str] = []

    class RacingClient(MemoryClient):
        def query(self, sql: str) -> tuple[list[str], list[tuple]]:
            found = super().query(sql)
            if "FROM sessions" in sql and not raced:
                raced.append(sql)
                hook = Record(
                    agent_id="factory-droid",
                    harness_session_id="raced-open",
                    kind="user_msg",
                    ts=now(),
                    source_key="prompt-1",
                    content="hello",
                )
                assert deliver(live_cfg, [hook], deadline=10).written is not None
            return found

    tools = MemoryTools(
        live_cfg,
        "factory-droid",
        harness_session_id="raced-open",
        project="demo",
        client_factory=RacingClient.from_config,
    )
    try:
        kept = tools.remember("Written while a hook opened the session", "observation")
    finally:
        tools.close()
    assert raced
    assert kept["queued"] is False
    assert q(
        live_client,
        f"SELECT count(*) FROM sessions WHERE session_id = {sql_literal(tools.session_id)}",
    ) == [(1,)]
    assert q(
        live_client,
        f"SELECT count(*) FROM memories WHERE memory_id = {sql_literal(kept['memory_id'])}",
    ) == [(1,)]


def test_session_and_event_shape_match_online_and_replayed(down_cfg):
    """A queued write replayed from the spool matches an online write for both session shape
    and blob-spilled event accounting."""
    big = ("A lesson that is far too long to keep inline. " * 800).strip()
    assert len(big.encode()) > blobs.BLOB_THRESHOLD
    queued_tools = MemoryTools(down_cfg, "amp", harness_session_id="spool-first", project="demo")
    online_tools = MemoryTools(down_cfg, "amp", harness_session_id="online-first", project="demo")
    big_queued = MemoryTools(down_cfg, "amp", harness_session_id="big-queued", project="demo")
    big_online = MemoryTools(down_cfg, "amp", harness_session_id="big-online", project="demo")
    try:
        assert queued_tools.remember("Queued before the session existed", "observation")["queued"]
        assert big_queued.remember(big, "observation", scope="replayed")["queued"]
        server = MemoryServer(down_cfg, export_interval_hours=0)
        server.start()
        try:
            assert replay_spool(down_cfg).failed_lines == 0
            written = online_tools.remember("Written while the server was up", "observation")
            assert written["queued"] is False
            assert big_online.remember(big, "observation", scope="online")["queued"] is False
            with MemoryClient.from_config(down_cfg) as client:
                online = session_shape(client, online_tools.session_id)
                assert online[2] == "demo"
                assert online[5] == {"via": "mem-mcp", "own_session": False, "session_link": "env"}
                assert session_shape(client, queued_tools.session_id) == online
                expected = [("mcp", "mem_mcp_v1", ["non_mcp_activity_unobserved"])]
                assert observations(client, online_tools.session_id) == expected
                assert observations(client, queued_tools.session_id) == expected

                [replayed_event] = write_events(client, big_queued.session_id)
                [online_event] = write_events(client, big_online.session_id)
                assert q(
                    client,
                    "SELECT DISTINCT content FROM memories WHERE scope IN ('replayed', 'online')",
                ) == [(big,)]
        finally:
            server.stop()
    finally:
        queued_tools.close()
        online_tools.close()
        big_queued.close()
        big_online.close()
    digest = blobs.content_hash(big)
    assert replayed_event == (
        "memory",
        blobs.INLINE_BYTES,
        digest,
        len(big),
        True,
        f"{digest[:2]}/{digest}.txt",
        len(big) // 4,
    )
    assert online_event == replayed_event
    assert (down_cfg.blob_dir / online_event[5]).read_text() == big


def test_recall_event_accounting_and_mem_graph_command_session(
    live_cfg, live_client, monkeypatch, capsys
):
    tools = MemoryTools(live_cfg, "jetbrains-junie", project="demo")
    try:
        got = tools.recall("which package manager")
    finally:
        tools.close()
    assert q(
        live_client,
        "SELECT role, content, content_bytes, truncated, token_estimate FROM events "
        f"WHERE event_id = {sql_literal(got['request_event_id'])}",
    ) == [("memory", "which package manager", 21, False, 5)]

    # `mem graph` runs through the MCP tools' code, and records itself as a CLI command.
    with monkeypatch.context() as mp:
        for var in ("AGENT_MEMORY_HOME", "AGENT_MEMORY_HOST", "AGENT_MEMORY_PORT"):
            mp.delenv(var, raising=False)
        base = ["--home", str(live_cfg.home), "--port", str(live_cfg.port), "graph"]
        assert main([*base, "entities", "--scope", "command-session"]) == 0
    capsys.readouterr()
    [(sid,)] = q(
        live_client,
        "SELECT session_id::VARCHAR FROM sessions "
        "WHERE agent_id = 'human' AND harness_session_id LIKE 'graph-%'",
    )
    assert session_shape(live_client, sid)[5] == {"via": "mem graph"}
    assert observations(live_client, sid) == [
        ("record", "mem_cli_v1", ["no_complete_capture_evidence"])
    ]
    assert q(
        live_client,
        f"SELECT coverage_source_mode FROM session_summary WHERE session_id = {sql_literal(sid)}",
    ) == [("record",)]


# The session module itself


def test_ledger_session_open_idempotency_redaction_and_unknown_agent(live_cfg, live_client):
    redactor = make_redactor(live_cfg)
    session = LedgerSession(
        "factory-droid",
        "opened-twice",
        SessionInfo(project="demo", metadata={"origin": "https://bot:hunter2secret@example.test"}),
        Observed("a test", "record", "test_v1"),
    )
    session.open(live_client, redactor)
    session.open(live_client, redactor)
    assert session_shape(live_client, session.session_id) == (
        "factory-droid",
        "global",
        "demo",
        None,
        "partial",
        {"via": "a test", "origin": "https://[REDACTED:url_credentials]@example.test"},
    )
    assert observations(live_client, session.session_id) == [
        ("record", "test_v1", ["no_complete_capture_evidence"])
    ]

    bad_session = LedgerSession(
        "nobody-registered", "x", SessionInfo(), Observed("a test", "record", "test_v1")
    )
    with pytest.raises(UnknownAgent, match="unknown agent 'nobody-registered'"):
        bad_session.open(live_client, redactor)
    assert q(live_client, "SELECT count(*) FROM sessions WHERE agent_id = 'nobody-registered'") == [
        (0,)
    ]
