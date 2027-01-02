"""Regression checks for persistence issues found by the whole-codebase audit."""

from __future__ import annotations

import fcntl
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import duckdb
import pytest

from agent_memory import db
from agent_memory.capture import ids
from agent_memory.capture.pipeline import deliver, replay_spool
from agent_memory.capture.record import SessionInfo, now
from agent_memory.capture.redact import Redactor
from agent_memory.capture.spool import Spool
from agent_memory.capture.writer import Writer
from agent_memory.db import MemoryClient, MemoryServer, sql_literal
from agent_memory.mcp_server.tools import MemoryTools
from tests.support import RecordingClient
from tests.test_writer import rec

SECRET = "synthetic-audit-sensitive-value"


def test_structured_credentials_use_existing_assignment_rules(down_cfg):
    payload = {
        "nested": [{"password": SECRET, "api_key": SECRET}],
        "description": SECRET,
        "token_estimate": 200,
        "short": "safe",
    }
    redactor = Redactor()
    clean, count = redactor.value(payload)
    assert clean["nested"] == [
        {"password": "[REDACTED:generic_assignment]", "api_key": "[REDACTED:generic_assignment]"}
    ]
    assert clean["description"] == SECRET
    assert clean["token_estimate"] == 200
    assert count == 2
    assert redactor.value(clean) == (clean, 0)
    assert Redactor(rules=[]).value(payload) == (payload, 0)
    exact = Redactor(extra_secrets=[SECRET])
    assert exact.value({"password": SECRET}) == ({"password": "[REDACTED:mem_token]"}, 1)
    (path,) = deliver(
        down_cfg,
        [rec("audit-fields", "note", "n", payload={"password": SECRET})],
        spool_only=True,
    ).spooled
    assert SECRET not in path.read_text()


@pytest.mark.parametrize("valid_json", [False, True])
def test_rejected_spool_lines_cannot_hide_escaped_secrets(live_cfg, live_client, valid_json):
    secret = live_cfg.read_token()
    escaped = f"\\u{ord(secret[0]):04x}" + secret[1:]
    spool = Spool(live_cfg.spool_dir)
    record = rec(f"audit-escaped-{valid_json}", "note", "good")
    (path,) = spool.append([record])
    line = '{"v":999,"payload":{"credential":"' + escaped + '"}}'
    with path.open("a") as stream:
        stream.write((line if valid_json else line + " malformed") + "\n")
    assert replay_spool(live_cfg).failed_lines == 1
    for directory in (spool.done_dir, spool.failed_dir):
        for archived in directory.rglob("*.jsonl"):
            for raw in archived.read_text().splitlines():
                # Decode JSON escapes, including those embedded in an invalid record.
                assert secret not in raw.replace(f"\\u{ord(secret[0]):04x}", secret[0])
    sid = ids.session_id(record.agent_id, record.harness_session_id)
    rows = live_client.query(
        f"SELECT payload::JSON::VARCHAR FROM events WHERE session_id = {sql_literal(sid)}"
    )[1]
    assert secret not in repr([json.loads(row[0]) for row in rows if row[0]])


def test_poison_recovery_parent_links_failed_children_and_cycles(live_cfg, live_client):
    spool = Spool(live_cfg.spool_dir)

    # Reversed tool_result keeps its parent_event_id link when a sibling is poison.
    call = rec("audit-poison-order", "tool_call", "tool")
    result = replace(call, kind="tool_result", parent_key="tool")
    poison = replace(call, kind="memory_write", source_key="poison", memory={"content": ""})
    spool.append([result, call, poison])
    assert replay_spool(live_cfg).failed_lines == 1
    eid = ids.event_id(call.agent_id, call.harness_session_id, call.kind, call.source_key)
    sid = ids.session_id(call.agent_id, call.harness_session_id)
    assert live_client.query(
        "SELECT parent_event_id::VARCHAR FROM events "
        f"WHERE session_id = {sql_literal(sid)} AND kind = 'tool_result'"
    )[1] == [(eid,)]

    # Children of a failed parent are not written while unrelated healthy records land.
    parent = rec("audit-failed-parent", "tool_call", "tool", memory={"content": ""})
    child_result = replace(parent, kind="tool_result", memory=None, parent_key="tool")
    healthy = rec("audit-failed-parent", "note", "healthy")
    spool.append([child_result, healthy, parent])
    assert replay_spool(live_cfg).failed_lines == 2
    parent_sid = ids.session_id(parent.agent_id, parent.harness_session_id)
    assert live_client.query(
        f"SELECT kind FROM events WHERE session_id = {sql_literal(parent_sid)} "
        "AND kind != 'capture_error'"
    )[1] == [("note",)]

    # Cyclic records are quarantined while unrelated records are written.
    cyclic = rec("audit-replay-cycle", "note", "cycle", parent_key="cycle", parent_kind="note")
    cycle_healthy = rec("audit-replay-cycle", "note", "healthy")
    spool.append([cyclic, cycle_healthy])
    assert replay_spool(live_cfg).failed_lines == 1
    cycle_sid = ids.session_id(cyclic.agent_id, cyclic.harness_session_id)
    assert live_client.query(
        f"SELECT content FROM events WHERE session_id = {sql_literal(cycle_sid)} AND kind = 'note'"
    )[1] == [("note healthy",)]


def test_spool_writer_and_replay_redact_all_persisted_copies(live_cfg, live_client):
    secret = live_cfg.read_token()
    record = rec(
        "audit-private",
        "memory_write",
        "m1",
        content=secret,
        payload={"nested": [secret], secret: "sensitive key"},
        raw={"input": secret},
        session=SessionInfo(cwd=f"/tmp/{secret}", metadata={"nested": [secret]}),
        memory={"content": secret, "metadata": {"nested": [secret]}},
    )
    delivery = deliver(live_cfg, [record], spool_only=True)
    assert secret not in delivery.spooled[0].read_text()
    replay_spool(live_cfg)
    for table in ("events", "sessions", "memories"):
        assert secret not in repr(live_client.query(f"SELECT * FROM {table}")[1])
    sid = ids.session_id(record.agent_id, record.harness_session_id)
    ((redacted, payload),) = live_client.query(
        "SELECT redactions > 0, payload::JSON::VARCHAR FROM events "
        f"WHERE session_id = {sql_literal(sid)}"
    )[1]
    assert redacted
    # The raw input is stored without the secret, not left out.
    assert json.loads(payload)["raw"] == {"input": "[REDACTED:mem_token]"}

    # Writer redacts queued memory keys/metadata and action reasons.
    writer = Writer(live_client, live_cfg.blob_dir, Redactor(extra_secrets=[SECRET]))
    memory = rec(
        "audit-writer-private",
        "memory_write",
        "m",
        memory={"content": "safe", "key": SECRET, "metadata": {"nested": [SECRET]}},
    )
    mid = ids.memory_id(memory.agent_id, memory.harness_session_id, memory.source_key)
    action = replace(
        memory,
        source_key="a",
        memory=None,
        action={"action": "confirm", "memory_id": mid, "reason": SECRET},
    )
    writer.write([memory, action])
    for table in ("memories", "memory_actions"):
        assert SECRET not in repr(live_client.query(f"SELECT * FROM {table}")[1])

    # Replay redacts archived done/ and quarantined failed/ lines, including malformed lines.
    spool = Spool(live_cfg.spool_dir)
    (path,) = spool.append(
        [
            rec("audit-old-spool", "note", "n", content=secret),
            rec(
                "audit-old-spool",
                "memory_write",
                "bad",
                memory={"content": "", "metadata": {"s": secret}},
            ),
        ]
    )
    with path.open("a") as stream:
        stream.write(f"not JSON {secret}\n")
    replay_result = replay_spool(live_cfg)
    assert replay_result.failed_lines == 2
    for directory in (spool.done_dir, spool.failed_dir):
        for archived in directory.rglob("*.jsonl"):
            assert secret not in archived.read_text()


@pytest.mark.parametrize("operation", ["recall", "graph", "review", "remember", "merge"])
def test_mcp_redacts_before_deriving_persisted_values(live_cfg, live_client, operation):
    secret = live_cfg.read_token()
    with_tools = MemoryTools(
        live_cfg, "factory-droid", harness_session_id=f"audit-mcp-{operation}", project="audit"
    )
    try:
        if operation == "recall":
            result = with_tools.recall(secret, scopes=[secret], types=[secret])
        elif operation == "graph":
            result = with_tools.graph(secret, scopes=[secret], types=[secret])
        elif operation == "review":
            memory = with_tools.remember("safe", "fact")
            result = with_tools.review("confirm", memory["memory_id"], secret)
        elif operation == "remember":
            result = with_tools.remember("safe", "fact", scope=secret, key=secret)
        else:
            with_tools.relate("old-service", "uses", "database")
            result = with_tools.merge_entity("old-service", secret, secret)
            assert result["superseded"]
        assert not result.get("degraded")
        assert not result.get("queued")
        for table in ("events", "retrievals", "memories", "memory_actions"):
            column = "created_by_session" if table == "memories" else "session_id"
            assert secret not in repr(
                live_client.query(
                    f"SELECT * FROM {table} WHERE {column} = {sql_literal(with_tools.session_id)}"
                )[1]
            )
    finally:
        with_tools.close()


def test_replay_does_not_archive_a_concurrent_append(live_cfg, live_client):
    spool = Spool(live_cfg.spool_dir)
    first = rec("audit-append", "note", "first")
    second = replace(first, source_key="second")
    spool.append([first])
    appended = False

    class InterleavingClient(MemoryClient):
        def insert(self, rows_by_table):
            nonlocal appended
            if not appended:
                appended = True
                spool.append([second])
            return super().insert(rows_by_table)

    replay_spool(live_cfg, client_factory=InterleavingClient.from_config)
    assert sum(s.lines for s in spool.status()) == 1
    replay_spool(live_cfg)
    sid = ids.session_id(first.agent_id, first.harness_session_id)
    assert live_client.query(f"SELECT count(*) FROM events WHERE session_id = {sql_literal(sid)}")[
        1
    ] == [(2,)]


def test_claim_waits_for_an_appender_with_an_open_descriptor(live_cfg):
    spool = Spool(live_cfg.spool_dir)
    first = rec("audit-open-append", "note", "first")
    second = replace(first, source_key="second")
    (path,) = spool.append([first])
    lock_path = path.with_suffix(".lock")

    with ThreadPoolExecutor(max_workers=2) as pool:
        # 1. Holding the real OS session lock blocks replay's claim until the appender finishes.
        lock_fd = os.open(lock_path, os.O_WRONLY | os.O_CREAT, 0o600)
        with os.fdopen(lock_fd, "w") as lock_stream:
            fcntl.flock(lock_stream, fcntl.LOCK_EX)
            replay = pool.submit(replay_spool, live_cfg)
            try:
                time.sleep(0.15)
                assert not replay.done()
                assert path.exists()
                with path.open("a", encoding="utf-8") as fh:
                    fh.write(second.to_json() + "\n")
            finally:
                fcntl.flock(lock_stream, fcntl.LOCK_UN)
        assert replay.result(timeout=5).inserted == 3
        assert spool.pending() == []

        # 2. Spool.append coordinates on the exact same OS lock file.
        other_first = rec("audit-open-append-2", "note", "first")
        other_second = replace(other_first, source_key="second")
        (other_path,) = spool.append([other_first])
        other_lock_fd = os.open(other_path.with_suffix(".lock"), os.O_WRONLY | os.O_CREAT, 0o600)
        with os.fdopen(other_lock_fd, "w") as lock_stream:
            fcntl.flock(lock_stream, fcntl.LOCK_EX)
            append = pool.submit(spool.append, [other_second])
            try:
                time.sleep(0.15)
                assert not append.done()
            finally:
                fcntl.flock(lock_stream, fcntl.LOCK_UN)
        append.result(timeout=5)
        assert len(other_path.read_text(encoding="utf-8").splitlines()) == 2
        assert replay_spool(live_cfg).inserted == 3
        assert spool.pending() == []


def test_replay_lock_and_interrupted_claim_recovery(live_cfg, live_client):
    spool = Spool(live_cfg.spool_dir)
    spool.append([rec("audit-overlap", "note", "n")])
    with spool.replay_lock() as acquired:
        assert acquired is True
        assert replay_spool(live_cfg).files == 0
        assert len(spool.pending()) == 1
    assert replay_spool(live_cfg).files == 1
    assert spool.pending() == []
    overlap_sid = ids.session_id("factory-droid", "audit-overlap")
    assert live_client.query(
        f"SELECT count(*) FROM events WHERE session_id = {sql_literal(overlap_sid)}"
    )[1] == [(1,)]

    spool.append([rec("audit-interrupted", "note", "first")])
    claimed = spool.claim(spool.pending()[0])
    assert claimed.path.parent == spool.root / "replaying" / "factory-droid"
    spool.append([rec("audit-interrupted", "note", "second")])
    result = replay_spool(live_cfg)
    assert result.inserted == 3
    assert spool.pending() == []
    interrupted_sid = ids.session_id("factory-droid", "audit-interrupted")
    assert live_client.query(
        f"SELECT content FROM events WHERE session_id = {sql_literal(interrupted_sid)} "
        "ORDER BY content"
    )[1] == [("note first",), ("note second",)]


def test_queued_review_redacts_before_spooling_and_replay(down_cfg):
    secret = down_cfg.read_token()
    server = MemoryServer(down_cfg, export_interval_hours=0)
    tools = MemoryTools(down_cfg, "factory-droid", harness_session_id="audit-queued-review")
    server.start()
    try:
        memory = tools.remember("safe queued review target", "fact")
    finally:
        tools.close()
        server.stop()
    result = tools.review("confirm", memory["memory_id"], secret)
    assert result["queued"]
    assert secret not in Path(result["spool"][0]).read_text()
    tools.close()
    server.start()
    try:
        replay_spool(down_cfg)
        with MemoryClient.from_config(down_cfg) as client:
            assert secret not in repr(client.query("SELECT * FROM memory_actions")[1])
    finally:
        server.stop()


def test_writer_deep_dependencies_and_batch_deduplication(live_cfg, live_client):
    writer = Writer(live_client, live_cfg.blob_dir, Redactor())
    root = rec("audit-depth", "note", "root")
    child = replace(root, source_key="child", parent_key="root", parent_kind="note")
    leaf = replace(child, source_key="leaf", parent_key="child")
    assert writer.write([leaf, child, root]).events == 3
    assert writer.write([leaf, child, root]).skipped == 3

    memory = rec("audit-duplicate", "memory_write", "m", memory={"content": "one fact"})
    mid = ids.memory_id(memory.agent_id, memory.harness_session_id, memory.source_key)
    action = replace(
        memory, source_key="a", memory=None, action={"memory_id": mid, "action": "confirm"}
    )
    result = writer.write([memory, memory, action, action])
    assert (result.events, result.memories, result.actions, result.skipped) == (2, 1, 1, 2)
    assert writer.write([memory, action]).inserted == 0
    assert live_client.query(
        f"SELECT count(*) FROM memory_sources WHERE memory_id = {sql_literal(mid)}"
    )[1] == [(1,)]


def test_writer_queries_only_incoming_events_and_their_parents(live_cfg):
    queries: list[tuple[str, int]] = []
    with RecordingClient.recording(queries)(live_cfg) as client:
        writer = Writer(client, live_cfg.blob_dir, Redactor())
        history = [rec("audit-bounded-lookup", "tool_call", str(i)) for i in range(1100)]
        writer.write(history)
        queries.clear()
        child = rec("audit-bounded-lookup", "tool_result", "0", parent_key="0")
        assert writer.write([child]).events == 1
        event_queries = [
            (sql, count)
            for sql, count in queries
            if sql.startswith("SELECT event_id::VARCHAR FROM events")
        ]
        assert all("event_id IN (" in sql for sql, _ in event_queries)
        assert [count for _, count in event_queries] == [1]
        queries.clear()
        assert writer.write(history).skipped == 1100
        event_queries = [
            (sql, count)
            for sql, count in queries
            if sql.startswith("SELECT event_id::VARCHAR FROM events")
        ]
        assert all("event_id IN (" in sql for sql, _ in event_queries)
        assert [count for _, count in event_queries] == [500, 500, 100]


@pytest.mark.parametrize("size", [1, 3])
def test_writer_rejects_parent_cycles_before_inserting(live_cfg, live_client, size):
    writer = Writer(live_client, live_cfg.blob_dir, Redactor())
    records = [
        rec(
            f"audit-cycle-{size}",
            "note",
            str(i),
            parent_key=str((i + 1) % size),
            parent_kind="note",
        )
        for i in range(size)
    ]
    result = writer.write(records)
    assert [r.index for r in result.rejected] == list(range(size))
    assert all("cycl" in r.reason for r in result.rejected)
    sid = ids.session_id(records[0].agent_id, records[0].harness_session_id)
    assert live_client.query(
        f"SELECT count(*) FROM sessions WHERE session_id = {sql_literal(sid)}"
    )[1] == [(0,)]


@pytest.mark.parametrize("payload", [{"payload": {"bad": object()}}, {"seq": "not an integer"}])
def test_failed_stage_cleans_up_and_client_can_retry(live_client, payload):
    for _ in range(2):
        with pytest.raises((TypeError, duckdb.Error)):
            live_client.insert({"events": [payload]})
        assert (
            live_client.con.execute(
                "SELECT table_name FROM duckdb_tables() "
                "WHERE temporary AND table_name LIKE 'stage_%'"
            ).fetchall()
            == []
        )
    sid = live_client.new_ids()[0]
    live_client.insert(
        {
            "sessions": [
                {
                    "session_id": sid,
                    "agent_id": "factory-droid",
                    "capture_completeness": "full",
                    "started_at": now(),
                }
            ],
            "events": [
                {
                    "event_id": live_client.new_ids()[0],
                    "session_id": sid,
                    "kind": "note",
                    "content": "valid after failed stage",
                    "seq": 0,
                    "ts": now(),
                }
            ],
        }
    )
    assert live_client.query(f"SELECT content FROM events WHERE session_id = {sql_literal(sid)}")[
        1
    ] == [("valid after failed stage",)]


@pytest.mark.parametrize("failure", ["copy", "publish"])
def test_failed_export_cleans_only_its_staging(live_client, tmp_path, monkeypatch, failure):
    previous = live_client.export(tmp_path)
    unrelated = tmp_path / ".tmp-unrelated"
    unrelated.mkdir()
    real_replace = db.os.replace
    on_table_copied = None
    if failure == "copy":

        def fail_after_agents(table: str, _count: int) -> None:
            if table == "agents":
                raise OSError("synthetic copy failure")

        on_table_copied = fail_after_agents
    else:

        def fail_publish(source, target):
            if Path(target).name == "latest":
                raise OSError("synthetic publication failure")
            return real_replace(source, target)

        monkeypatch.setattr(db.os, "replace", fail_publish)
    with pytest.raises((OSError, duckdb.Error)):
        live_client.export(tmp_path, on_table_copied=on_table_copied)
    assert (tmp_path / "latest").resolve() == previous
    assert set(tmp_path.glob(".tmp-*")) == {unrelated}
    assert not list(tmp_path.glob(".latest-*"))
    monkeypatch.undo()
    assert live_client.export(tmp_path).is_dir()
