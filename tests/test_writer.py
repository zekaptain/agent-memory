"""The writer against a live server: idempotence, ordering, redaction, blobs, sessions."""

from __future__ import annotations

import threading
from datetime import UTC, datetime, timedelta
from typing import Any

import duckdb
import pytest

from agent_memory.capture import blobs, ids
from agent_memory.capture.record import Record, SessionInfo
from agent_memory.capture.redact import Redactor
from agent_memory.capture.writer import Writer
from agent_memory.config import Config
from agent_memory.db import (
    AgentMemoryError,
    MemoryClient,
    MemoryServer,
    initialize_home,
    sql_literal,
)
from agent_memory.smoke import free_port

NOW = datetime(2026, 10, 25, 12, 0, tzinfo=UTC)


@pytest.fixture
def writer(live_cfg, live_client) -> Writer:
    return Writer(live_client, live_cfg.blob_dir, Redactor())


def rec(hsid: str, kind: str, key: str, **over: Any) -> Record:
    base: dict[str, Any] = {
        "agent_id": "factory-droid",
        "harness_session_id": hsid,
        "kind": kind,
        "ts": NOW,
        "source_key": key,
        "content": f"{kind} {key}",
    }
    return Record(**{**base, **over})


def rows(client, sql):
    return client.query(sql)[1]


def test_replay_is_a_no_op(writer, live_client):
    hsid = "w-replay"
    batch = [
        rec(
            hsid,
            "session_start",
            "s",
            session=SessionInfo(cwd="/x/demo", model="m1", started_at=NOW - timedelta(minutes=1)),
        ),
        rec(hsid, "user_msg", "u1", seq=1),
        rec(hsid, "tool_call", "t1", seq=2),
        rec(hsid, "tool_result", "t1", seq=3, parent_key="t1"),
    ]
    first = writer.write(batch)
    assert (first.sessions, first.events, first.skipped) == (1, 4, 0)
    second = writer.write(batch)
    assert (second.sessions, second.events, second.skipped) == (0, 0, 4)
    sid = ids.session_id("factory-droid", hsid)
    assert rows(
        live_client, f"SELECT count(*) FROM events WHERE session_id = {sql_literal(sid)}"
    ) == [(4,)]
    session = rows(
        live_client,
        "SELECT agent_id, harness_session_id, model, project, cwd, capture_completeness, "
        f"started_at::VARCHAR FROM sessions WHERE session_id = {sql_literal(sid)}",
    )
    assert session[0][:6] == ("factory-droid", hsid, "m1", "demo", "/x/demo", "partial")
    assert session[0][6].startswith("2026-10-25")


def test_writer_parent_linking_order_orphan_and_later_write(writer, live_client):
    # Reversed batch order links tool_result to tool_call.
    hsid_order = "w-order"
    batch = [
        rec(hsid_order, "tool_result", "t1", seq=2, parent_key="t1"),
        rec(hsid_order, "tool_call", "t1", seq=1),
    ]
    assert writer.write(batch).events == 2
    sid_order = ids.session_id("factory-droid", hsid_order)
    parent = ids.event_id("factory-droid", hsid_order, "tool_call", "t1")
    assert rows(
        live_client,
        "SELECT parent_event_id::VARCHAR FROM events "
        f"WHERE session_id = {sql_literal(sid_order)} AND kind = 'tool_result'",
    ) == [(parent,)]

    # Unseen call stays unlinked with unresolved_parent metadata.
    hsid_orphan = "w-orphan"
    orphan_result = writer.write([rec(hsid_orphan, "tool_result", "ghost", parent_key="ghost")])
    assert orphan_result.events == 1
    assert orphan_result.unresolved_parents == ["ghost"]
    sid_orphan = ids.session_id("factory-droid", hsid_orphan)
    orphan_got = rows(
        live_client,
        "SELECT parent_event_id, payload::JSON::VARCHAR FROM events "
        f"WHERE session_id = {sql_literal(sid_orphan)}",
    )
    assert orphan_got[0][0] is None
    assert '"unresolved_parent":"ghost"' in orphan_got[0][1].replace(" ", "")

    # Parent already in the ledger is linked on a later write.
    hsid_later = "w-later"
    writer.write([rec(hsid_later, "tool_call", "t1")])
    writer.write([rec(hsid_later, "tool_result", "t1", parent_key="t1")])
    sid_later = ids.session_id("factory-droid", hsid_later)
    assert rows(
        live_client,
        f"SELECT count(*) FROM events WHERE session_id = {sql_literal(sid_later)} "
        "AND parent_event_id IS NOT NULL",
    ) == [(1,)]


def test_writer_redacts_and_spills_large_content_to_blob(writer, live_client, live_cfg):
    hsid_redact = "w-redact"
    writer.write(
        [
            rec(
                hsid_redact,
                "user_msg",
                "u1",
                content="key ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghij0123 and more",
                payload={"env": {"API_KEY": "API_KEY=abcdefgh12345678"}},
            )
        ]
    )
    sid_redact = ids.session_id("factory-droid", hsid_redact)
    content, redactions, payload = rows(
        live_client,
        "SELECT content, redactions, payload::JSON::VARCHAR FROM events "
        f"WHERE session_id = {sql_literal(sid_redact)}",
    )[0]
    assert content == "key [REDACTED:github_token] and more"
    assert redactions == 2
    assert "abcdefgh12345678" not in payload
    assert "[REDACTED:generic_assignment]" in payload

    hsid_blob = "w-blob"
    big = "x" * (blobs.BLOB_THRESHOLD + 1)
    writer.write([rec(hsid_blob, "tool_result", "big", content=big)])
    sid_blob = ids.session_id("factory-droid", hsid_blob)
    (content_len, truncated, blob_ref, content_hash, content_bytes, tokens) = rows(
        live_client,
        "SELECT length(content), truncated, blob_ref, content_hash, content_bytes, token_estimate "
        f"FROM events WHERE session_id = {sql_literal(sid_blob)}",
    )[0]
    assert (content_len, truncated) == (blobs.INLINE_BYTES, True)
    assert (live_cfg.blob_dir / blob_ref).read_text() == big
    assert content_hash == blobs.content_hash(big)
    assert content_bytes == len(big)
    assert tokens == len(big) // 4


def test_writer_session_merging_tier_defaults_and_unknown_agent(writer, live_client):
    hsid = "w-merge"
    writer.write(
        [
            rec(hsid, "user_msg", "u1", session=SessionInfo(cwd="/p/alpha")),
            rec(
                hsid,
                "session_start",
                "s",
                ts=NOW - timedelta(seconds=5),
                session=SessionInfo(model="m2", harness_version="9"),
            ),
        ]
    )
    sid = ids.session_id("factory-droid", hsid)
    got = rows(
        live_client,
        "SELECT model, harness_version, project, "
        "epoch(started_at) = epoch(TIMESTAMPTZ '2026-10-25 11:59:55+00') FROM sessions "
        f"WHERE session_id = {sql_literal(sid)}",
    )
    assert got[0] == ("m2", "9", "alpha", True)

    tier_result = writer.write(
        [
            rec("w-amp", "user_msg", "u1", agent_id="amp"),
            rec("w-junie", "note", "n", agent_id="jetbrains-junie"),
        ]
    )
    assert tier_result.sessions == 2
    assert rows(
        live_client,
        "SELECT agent_id, capture_completeness FROM sessions "
        "WHERE harness_session_id IN ('w-amp', 'w-junie') ORDER BY agent_id",
    ) == [("amp", "partial"), ("jetbrains-junie", "partial")]

    before = rows(live_client, "SELECT count(*) FROM sessions")[0][0]
    bad_result = writer.write([rec("w-bad", "note", "n", agent_id="letta")])
    assert [(r.index, r.record.source_key) for r in bad_result.rejected] == [(0, "n")]
    assert "unknown agent" in bad_result.rejected[0].reason
    assert bad_result.inserted == 0
    assert rows(live_client, "SELECT count(*) FROM sessions")[0][0] == before


def test_two_writers_racing_on_a_new_session_both_land(live_cfg, live_client):
    hsid = "w-race"
    barrier = threading.Barrier(2)
    held: set[int] = set()

    class BarrierClient(MemoryClient):
        def insert(self, rows_by_table):
            # Hold each connection's first insert until both writers have done their pre-reads.
            if id(self) not in held:
                held.add(id(self))
                barrier.wait(10)
            return super().insert(rows_by_table)

    outcomes: dict[str, Any] = {}

    def write(record: Record) -> None:
        try:
            with BarrierClient.from_config(live_cfg) as client:
                outcomes[record.kind] = Writer(client, live_cfg.blob_dir, Redactor()).write(
                    [record]
                )
        except Exception as exc:
            outcomes[record.kind] = exc

    threads = [
        threading.Thread(target=write, args=(rec(hsid, "session_start", "s"),)),
        threading.Thread(target=write, args=(rec(hsid, "user_msg", "u1"),)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
    assert [type(outcomes[kind]).__name__ for kind in ("session_start", "user_msg")] == [
        "WriteResult",
        "WriteResult",
    ], outcomes
    assert [r.rejected for r in outcomes.values()] == [[], []]
    assert sum(r.sessions for r in outcomes.values()) == 1
    sid = ids.session_id("factory-droid", hsid)
    assert rows(
        live_client,
        f"SELECT kind FROM events WHERE session_id = {sql_literal(sid)} ORDER BY kind",
    ) == [("session_start",), ("user_msg",)]


def test_writer_rejection_isolation_dependents_session_and_coverage(writer, live_client):
    # A refused record is rejected while sibling records in the batch are written.
    hsid_partial = "w-partial"
    partial = writer.write(
        [
            rec(hsid_partial, "user_msg", "u1"),
            rec(hsid_partial, "memory_write", "bad", memory={"content": "", "type": "fact"}),
            rec(hsid_partial, "user_msg", "u2"),
        ]
    )
    assert [(r.index, r.record.source_key) for r in partial.rejected] == [(1, "bad")]
    assert "no content" in partial.rejected[0].reason
    assert (partial.sessions, partial.events) == (1, 2)
    sid_partial = ids.session_id("factory-droid", hsid_partial)
    assert rows(
        live_client,
        f"SELECT content FROM events WHERE session_id = {sql_literal(sid_partial)} "
        "ORDER BY content",
    ) == [("user_msg u1",), ("user_msg u2",)]

    # Records referring to a rejected record are rejected with it.
    hsid_dep = "w-dependents"
    dep = writer.write(
        [
            rec(hsid_dep, "tool_result", "t1", parent_key="t1"),
            rec(hsid_dep, "note", "healthy"),
            rec(hsid_dep, "tool_call", "t1", memory={"content": ""}),
        ]
    )
    reasons = {r.index: r.reason for r in dep.rejected}
    assert sorted(reasons) == [0, 2]
    assert "referenced record" in reasons[0]
    assert "no content" in reasons[2]
    sid_dep = ids.session_id("factory-droid", hsid_dep)
    assert rows(
        live_client, f"SELECT kind FROM events WHERE session_id = {sql_literal(sid_dep)}"
    ) == [("note",)]

    # An unexpected error rejects only the offending record.
    hsid_unexp = "w-unexpected"
    unexp = writer.write(
        [rec(hsid_unexp, "note", "ok"), rec(hsid_unexp, "note", "odd", content={"not": "text"})]
    )
    assert [r.index for r in unexp.rejected] == [1]
    assert "AttributeError" in unexp.rejected[0].reason
    sid_unexp = ids.session_id("factory-droid", hsid_unexp)
    assert rows(
        live_client, f"SELECT content FROM events WHERE session_id = {sql_literal(sid_unexp)}"
    ) == [("note ok",)]

    # Isolating a rejected record preserves batch session metadata.
    hsid_sess = "w-isolated-session"
    sess_res = writer.write(
        [
            rec(hsid_sess, "user_msg", "u1"),
            rec(hsid_sess, "memory_write", "bad", memory={"content": ""}),
            rec(hsid_sess, "session_start", "s", session=SessionInfo(cwd="/x/demo", model="m1")),
        ]
    )
    assert [r.index for r in sess_res.rejected] == [1]
    sid_sess = ids.session_id("factory-droid", hsid_sess)
    assert rows(
        live_client,
        f"SELECT model, project FROM sessions WHERE session_id = {sql_literal(sid_sess)}",
    ) == [("m1", "demo")]

    # Isolating a rejected record does not invent coverage observations.
    hsid_cov = "w-isolated-coverage"
    observation = {
        "source_mode": "transcript_import",
        "adapter_version": "test",
        "source_fingerprint": "sha256:synthetic",
        "range_start": 1,
        "range_end": 3,
    }
    cov_res = writer.write(
        [
            rec(hsid_cov, "session_start", "s", observation=observation),
            rec(hsid_cov, "memory_write", "bad", memory={"content": ""}),
            rec(hsid_cov, "user_msg", "u1"),
        ]
    )
    assert [r.index for r in cov_res.rejected] == [1]
    sid_cov = ids.session_id("factory-droid", hsid_cov)
    assert rows(
        live_client,
        f"SELECT source_mode FROM capture_observations WHERE session_id = {sql_literal(sid_cov)}",
    ) == [("transcript_import",)]


def test_an_unavailable_ledger_raises_instead_of_rejecting(tmp_path):
    outage_cfg = Config(home=tmp_path / "outage", port=free_port())
    initialize_home(outage_cfg)
    server = MemoryServer(outage_cfg, export_interval_hours=0)
    server.start()
    try:
        with MemoryClient.from_config(outage_cfg) as client:
            outage_writer = Writer(client, outage_cfg.blob_dir, Redactor())
            # Warm agent tiers so write() enters _write_once() and hits _ledger_unavailable().
            assert "factory-droid" in outage_writer.agent_tiers()
            server.stop()
            with pytest.raises((AgentMemoryError, duckdb.Error, OSError)):
                outage_writer.write([rec("w-outage", "note", "n")])
    finally:
        server.stop()


def test_queued_memory_and_action_records_create_rows(writer, live_client):
    hsid = "w-queued"
    memory_rec = rec(
        hsid,
        "memory_write",
        "mcp:1",
        memory={
            "content": "The deploy script lives in ops/deploy.sh",
            "type": "fact",
            "scope": "demo",
        },
    )
    writer.write([memory_rec])
    mid = ids.memory_id("factory-droid", hsid, "mcp:1")
    got = rows(
        live_client,
        f"SELECT content, scope, trust_level FROM memories WHERE memory_id = {sql_literal(mid)}",
    )
    assert got == [("The deploy script lives in ops/deploy.sh", "demo", "agent")]
    sources = rows(
        live_client,
        f"SELECT relation FROM memory_sources WHERE memory_id = {sql_literal(mid)}",
    )
    assert sources == [("derived_from",)]
    action_rec = rec(
        hsid,
        "memory_write",
        "mcp:2",
        action={"memory_id": mid, "action": "retire", "reason": "moved"},
    )
    result = writer.write([action_rec, memory_rec])
    assert (result.actions, result.memories, result.skipped) == (1, 0, 1)
    assert rows(
        live_client, f"SELECT status FROM memory_status WHERE memory_id = {sql_literal(mid)}"
    ) == [("retired",)]
    again = writer.write([action_rec])
    assert (again.actions, again.skipped) == (0, 1)


def test_agent_memory_write_cannot_claim_user_trust_on_replay(writer, live_client):
    hsid = "w-user-trust-refused"
    result = writer.write(
        [
            rec(hsid, "user_msg", "u1"),
            rec(
                hsid,
                "memory_write",
                "forged-user-trust",
                memory={
                    "content": "Forged user trust memory",
                    "type": "fact",
                    "scope": "demo",
                    "trust_level": "user",
                },
            ),
        ]
    )
    assert [(r.index, r.record.source_key) for r in result.rejected] == [(1, "forged-user-trust")]
    assert "trust_level='user'" in result.rejected[0].reason
    mid = ids.memory_id("factory-droid", hsid, "forged-user-trust")
    assert rows(live_client, f"SELECT 1 FROM memories WHERE memory_id = {sql_literal(mid)}") == []
    # A human record may claim trust_level="user".
    human_rec = rec(
        hsid,
        "memory_write",
        "human-user-trust",
        agent_id="human",
        memory={
            "content": "Genuine human rule",
            "type": "preference",
            "scope": "demo",
            "trust_level": "user",
        },
    )
    ok = writer.write([human_rec])
    assert ok.rejected == []
    hmid = ids.memory_id("human", hsid, "human-user-trust")
    assert rows(
        live_client,
        f"SELECT trust_level FROM memories WHERE memory_id = {sql_literal(hmid)}",
    ) == [("user",)]


def test_cyclic_queued_memory_corrections_are_rejected_without_corrupting_batch(
    writer, live_client
):
    hsid = "w-cyclic-corrections"
    mid_self = ids.memory_id("factory-droid", hsid, "self-cycle")
    mid_a = ids.memory_id("factory-droid", hsid, "cycle-a")
    mid_b = ids.memory_id("factory-droid", hsid, "cycle-b")
    healthy_key = "healthy-mem"
    mid_healthy = ids.memory_id("factory-droid", hsid, healthy_key)

    result = writer.write(
        [
            rec(
                hsid,
                "memory_write",
                "self-cycle",
                memory={
                    "content": "Self-superseding correction",
                    "type": "fact",
                    "scope": "demo",
                    "supersedes": mid_self,
                },
            ),
            rec(
                hsid,
                "memory_write",
                "cycle-a",
                memory={
                    "content": "Correction A",
                    "type": "fact",
                    "scope": "demo",
                    "supersedes": mid_b,
                },
            ),
            rec(
                hsid,
                "memory_write",
                "cycle-b",
                memory={
                    "content": "Correction B",
                    "type": "fact",
                    "scope": "demo",
                    "supersedes": mid_a,
                },
            ),
            rec(
                hsid,
                "memory_write",
                healthy_key,
                memory={
                    "content": "Unrelated healthy memory survives cyclic batch",
                    "type": "fact",
                    "scope": "demo",
                },
            ),
        ]
    )

    reasons = {r.record.source_key: r.reason for r in result.rejected}
    assert sorted(reasons) == ["cycle-a", "cycle-b", "self-cycle"]
    assert "cyclic queued correction references" in reasons["self-cycle"]
    assert "cyclic record references" in reasons["cycle-a"]
    assert "cyclic record references" in reasons["cycle-b"]
    assert result.memories == 1
    assert rows(
        live_client,
        "SELECT memory_id::VARCHAR, content FROM memories "
        f"WHERE memory_id IN ({sql_literal(mid_self)}, {sql_literal(mid_a)}, "
        f"{sql_literal(mid_b)}, {sql_literal(mid_healthy)})",
    ) == [(mid_healthy, "Unrelated healthy memory survives cyclic batch")]
