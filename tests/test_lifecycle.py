"""Lifecycle contracts through real MCP, capture and Quack connections."""

import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from threading import Barrier
from uuid import uuid4

import duckdb
import pytest

from agent_memory.capture.pipeline import deliver, replay_spool
from agent_memory.capture.record import Record, SessionInfo, now
from agent_memory.capture.redact import Redactor
from agent_memory.capture.spool import Spool
from agent_memory.capture.writer import Writer
from agent_memory.db import AgentMemoryError, MemoryClient, MemoryServer, sql_literal
from agent_memory.lifecycle import LifecycleError, LifecyclePlan, maintain_corrections
from agent_memory.mcp_server.tools import MemoryTools, ToolError
from agent_memory.review import reviewer
from tests.support import RecordingClient


@pytest.fixture
def tools(live_cfg):
    tool = MemoryTools(live_cfg, "factory-droid", project=f"lifecycle-{uuid4()}")
    yield tool
    tool.close()


@pytest.fixture
def human(live_cfg):
    tool = reviewer(live_cfg)
    yield tool
    tool.close()


def states(tools, *mids):
    client = tools._client_or_raise()
    return [tools._status_of(client, mid) for mid in mids]


def test_proposal_approval_guards_and_forged_legacy_rejection(tools, human):
    old = tools.remember("original", "fact")["memory_id"]
    new = tools.remember("replacement", "fact", supersedes=old, trust_level="tool")
    mid = new["memory_id"]
    assert states(tools, old, mid) == ["active", "quarantined"]
    assert new["pending_reason"] == "awaiting_approval"
    tools.review("confirm", mid, "evidence only")
    assert states(tools, old, mid) == ["active", "quarantined"]
    human.review("approve", mid, "verified correction")
    assert states(tools, old, mid) == ["superseded", "active"]
    tools.review("quarantine", mid, "withdraw approval")
    tools.review("retire", mid, "withdraw correction")
    tools.review("confirm", old, "not restoration")
    assert states(tools, old, mid) == ["superseded", "retired"]
    assert tools.recall("")["items"] == []

    cross_old = tools.remember("cross-old", "fact")["memory_id"]
    with pytest.raises(ToolError, match="cross-scope"):
        tools.remember("cross-new", "fact", supersedes=cross_old, scope="another-scope")
    cross_new = tools.remember("cross-new", "fact", supersedes=cross_old, trust_level="tool")[
        "memory_id"
    ]
    with pytest.raises(ToolError, match=r"cycle|pending predecessor"):
        tools.remember("cross-old", "fact", supersedes=cross_new)
    assert (
        tools.remember("cross-new", "fact", supersedes=cross_old, trust_level="tool")["memory_id"]
        == cross_new
    )
    human.review("approve", cross_new, "approve once")
    assert states(tools, cross_old, cross_new) == ["superseded", "active"]
    assert tools.status()["spool_pending_lines"] == 0

    forged_old = tools.remember("forged-old", "fact")["memory_id"]
    forged_new = tools.remember("forged-new", "fact", supersedes=forged_old, trust_level="tool")[
        "memory_id"
    ]
    client = tools._client_or_raise()
    _, rows = client.query(
        "SELECT action_id::VARCHAR, event_id::VARCHAR FROM memory_actions "
        f"WHERE memory_id = '{forged_new}' AND action = 'propose_correction'"
    )
    with pytest.raises(duckdb.Error, match="invalid acceptance"):
        client.insert(
            {
                "memory_replacements": [
                    {
                        "predecessor_id": forged_old,
                        "successor_id": forged_new,
                        "proposal_id": rows[0][0],
                        "evidence_event_id": rows[0][1],
                        "method": "legacy_trusted_at_creation",
                    }
                ]
            }
        )
    assert states(tools, forged_old, forged_new) == ["active", "quarantined"]


def test_future_valid_from_and_valid_to_recall_and_pending_predecessor(tools):
    future = (datetime.now(UTC) + timedelta(days=1)).isoformat()
    past = (datetime.now(UTC) - timedelta(days=1)).isoformat()
    old = tools.remember("original", "fact")["memory_id"]
    new = tools.remember("future replacement", "fact", supersedes=old, valid_from=future)
    ended = tools.remember("ended", "fact", valid_to=past)
    assert states(tools, old, new["memory_id"], ended["memory_id"]) == [
        "active",
        "pending",
        "expired",
    ]
    assert new["pending_reason"] == "valid_from"
    assert [item["memory_id"] for item in tools.recall("")["items"]] == [old]

    with pytest.raises(ToolError, match="pending predecessor"):
        tools.remember("newer", "fact", supersedes=new["memory_id"])
    assert [x["memory_id"] for x in tools.recall("")["items"]] == [old]


def test_dedup_correction_intent_trust_restoration_and_retired_sources(tools, human):
    old = tools.remember("orig-1", "fact")["memory_id"]
    canonical = tools.remember("canon-1", "fact")["memory_id"]
    result = tools.remember("canon-1", "fact", supersedes=old)
    assert result["memory_id"] == canonical
    assert result["deduplicated"]
    assert states(tools, old, canonical) == ["superseded", "active"]
    with pytest.raises(ToolError, match=r"stale|conflict"):
        tools.remember("competitor-1", "fact", supersedes=old)
    with pytest.raises(ToolError, match="self"):
        tools.remember("canon-1", "fact", supersedes=canonical)
    assert tools.status()["spool_pending_lines"] == 0

    future_old = tools.remember("orig-future", "fact")["memory_id"]
    future_canon = tools.remember("canon-future", "fact")["memory_id"]
    future = (datetime.now(UTC) + timedelta(days=1)).isoformat()
    future_res = tools.remember("canon-future", "fact", supersedes=future_old, valid_from=future)
    assert future_res["memory_id"] == future_canon
    assert future_res["correction_status"] == "pending"
    assert future_res["correction_pending_reason"] == "valid_from"
    assert states(tools, future_old, future_canon) == ["active", "active"]

    trust_old = tools.remember("orig-trust", "fact")["memory_id"]
    trust_canon = tools.remember("canon-trust", "fact")["memory_id"]
    trust_res = tools.remember("canon-trust", "fact", supersedes=trust_old, trust_level="tool")
    assert trust_res["correction_pending_reason"] == "awaiting_approval"
    assert states(tools, trust_old, trust_canon) == ["active", "active"]
    tools.review("confirm", trust_canon, "not approval")
    assert states(tools, trust_old, trust_canon) == ["active", "active"]
    human.review("approve", trust_canon, "approve correction")
    assert states(tools, trust_old, trust_canon) == ["superseded", "active"]

    restore_old = tools.remember("orig-restore", "fact")["memory_id"]
    changed = tools.remember("changed-restore", "fact", supersedes=restore_old)["memory_id"]
    restored = tools.remember("orig-restore", "fact", supersedes=changed)["memory_id"]
    assert restored not in (restore_old, changed)
    assert states(tools, restore_old, changed, restored) == ["superseded", "superseded", "active"]

    source = tools.recall("")["request_event_id"]
    retired_orig = tools.remember("same-retired", "fact")["memory_id"]
    tools.review("retire", retired_orig, "terminal")
    retired_dup = tools.remember("same-retired", "fact", source_event_ids=[source])
    assert retired_dup["memory_id"] == retired_orig
    assert retired_dup["status"] == "retired"
    _, rows = tools._client_or_raise().query(
        f"SELECT event_id::VARCHAR FROM memory_sources WHERE memory_id = '{retired_orig}'"
    )
    assert (source,) in rows
    assert len(rows) == 3
    assert human.review("approve", retired_orig, "not restoration")["status"] == "retired"


def test_offline_validation_and_queued_identity_dedup_on_replay(down_cfg):
    tool = MemoryTools(down_cfg, "factory-droid", project="queue")
    with pytest.raises(ToolError, match="interval"):
        tool.remember("bad range", "fact", valid_from="2026-01-02", valid_to="2026-01-01")
    with pytest.raises(ToolError, match="ISO-8601"):
        tool.remember("malformed timestamp", "fact", valid_from="not-a-timestamp")
    assert tool.status()["spool_pending_lines"] == 0

    queued = tool.remember("identical", "fact", trust_level="tool")["memory_id"]
    human = reviewer(down_cfg)
    assert human.review("approve", queued, "approve queued identity")["queued"]
    human.close()

    server = MemoryServer(down_cfg, export_interval_hours=0)
    server.start()
    accepted_tool = MemoryTools(down_cfg, "factory-droid", project="accepted-dedup")
    try:
        online = MemoryTools(down_cfg, "factory-droid", project="queue")
        canonical = online.remember("identical", "fact", trust_level="tool")["memory_id"]
        online.close()
        assert replay_spool(down_cfg).failed_lines == 0
        with MemoryClient.from_config(down_cfg) as client:
            _, rows = client.query(
                f"SELECT memory_id::VARCHAR FROM memories WHERE memory_id = '{queued}'"
            )
            assert rows == [(queued,)]
        assert states(tool, queued, canonical) == ["deduplicated", "active"]
        replacement = tool.remember("next", "fact", supersedes=canonical)["memory_id"]
        tool.review("quarantine", queued, "must review canonical, NOT successor")
        assert states(tool, canonical, replacement) == ["superseded", "active"]
        assert replay_spool(down_cfg).files == 0

        old_accepted = accepted_tool.remember("old", "fact")["memory_id"]
    finally:
        tool.close()
        accepted_tool.close()
        server.stop()

    queued_corr = accepted_tool.remember("new", "fact", supersedes=old_accepted)["memory_id"]
    server = MemoryServer(down_cfg, export_interval_hours=0)
    server.start()
    try:
        canonical_corr = accepted_tool.remember("new", "fact", supersedes=old_accepted)["memory_id"]
        assert replay_spool(down_cfg).failed_lines == 0
        assert states(accepted_tool, old_accepted, queued_corr, canonical_corr) == [
            "superseded",
            "deduplicated",
            "active",
        ]
    finally:
        accepted_tool.close()
        server.stop()


def wait_until(at):
    time.sleep(max(0, (at - datetime.now(UTC)).total_seconds()) + 0.02)


def waiting_correction(old, write, leads=(1.2, 5.0, 20.0, 80.0)):
    """Write a correction of `old` that waits for its time, on a machine of any speed.

    `write(old, due)` writes one dated `due` and returns its id and the status the ledger
    then gives it. `pending` says the writes were there first. Any other status says the
    time had already come: a correction that arrives then is applied at once and never
    waits as due work, so it becomes the memory to correct, with more time ahead.

    Returns the memory corrected, its correction, and the time the correction comes due.
    """
    for lead in leads:
        due = datetime.now(UTC) + timedelta(seconds=lead)
        new, status = write(old, due)
        if status == "pending":
            return old, new, due
        old = new
    raise AssertionError(f"a correction dated {leads[-1]} s ahead did not wait")


def test_due_approval_withdrawal_and_reapproval(tools, human):
    def propose_and_approve(old, due):
        new = tools.remember(
            f"due {due}", "fact", supersedes=old, trust_level="tool", valid_from=due.isoformat()
        )["memory_id"]
        return new, human.review("approve", new, "approved future correction")["status"]

    old, new, due = waiting_correction(
        tools.remember("old", "fact")["memory_id"], propose_and_approve
    )
    tools.review("quarantine", new, "withdraw before due")
    wait_until(due)
    assert [x["memory_id"] for x in tools.recall("")["items"]] == [old]
    assert states(tools, old, new) == ["active", "quarantined"]
    human.review("approve", new, "approve after boundary")
    assert states(tools, old, new) == ["superseded", "active"]


def test_startup_accepts_due_work_before_graph(down_cfg):
    server = MemoryServer(down_cfg, export_interval_hours=0)
    server.start()
    tool = MemoryTools(down_cfg, "factory-droid", project="startup")
    entity = ""
    old = ""
    new = ""
    due = datetime.now(UTC)
    try:
        for attempt, lead in enumerate((1.2, 5.0, 20.0, 80.0)):
            candidate_entity = f"StartupNode{attempt}"
            candidate_old = tool.relate(candidate_entity, "owns", "B")["memory_id"]
            candidate_due = datetime.now(UTC) + timedelta(seconds=lead)
            created = tool.remember(
                f"replaced edge {attempt}",
                "fact",
                supersedes=candidate_old,
                valid_from=candidate_due.isoformat(),
            )
            if states(tool, candidate_old, created["memory_id"]) == ["active", "pending"]:
                entity = candidate_entity
                old = candidate_old
                new = created["memory_id"]
                due = candidate_due
                break
        else:
            raise AssertionError("failed to schedule a pending correction before server stop")
        assert states(tool, old, new) == ["active", "pending"]
    finally:
        tool.close()
        server.stop()
    wait_until(due)
    server = MemoryServer(down_cfg, export_interval_hours=0)
    server.start()
    try:
        assert states(tool, old, new) == ["superseded", "active"]
        assert tool.graph(entity)["items"] == []
    finally:
        tool.close()
        server.stop()


def test_maintain_corrections_no_due_fast_path_and_bounded_batch(down_cfg):
    server = MemoryServer(down_cfg, export_interval_hours=0)
    server.start()
    queries: list[tuple[str, int]] = []
    tool = MemoryTools(
        down_cfg,
        "factory-droid",
        project="bounded",
        client_factory=RecordingClient.recording(queries),
    )

    def propose(old, due):
        new = tool.remember(f"due {due}", "fact", supersedes=old, valid_from=due.isoformat())
        return new["memory_id"], new["status"]

    try:
        client = tool._client_or_raise()
        queries.clear()
        maintain_corrections(client)
        assert len(queries) == 1
        assert "FROM pending_memory_corrections" in queries[0][0]
        assert "LIMIT 128" in queries[0][0]

        waiting = [
            waiting_correction(tool.remember(f"old {index}", "fact")["memory_id"], propose)
            for index in range(3)
        ]
        pairs = [(old, new) for old, new, _ in waiting]
        wait_until(max(due for _, _, due in waiting))
        assert maintain_corrections(client, limit=1) == 1
        assert sum(states(tool, old, new) == ["superseded", "active"] for old, new in pairs) == 1
        assert sum(states(tool, old, new) == ["active", "pending"] for old, new in pairs) == 2
        assert len(tool.recall("")["items"]) == 3
        assert all(states(tool, old, new) == ["superseded", "active"] for old, new in pairs)
    finally:
        tool.close()
        server.stop()


def test_concurrent_acceptance_has_one_winner(tools, live_cfg):
    old = tools.remember("original", "fact")["memory_id"]
    barrier = Barrier(2)
    held: set[int] = set()

    class SynchronizedClient(MemoryClient):
        def insert(self, rows_by_table):
            pairs = (
                list(rows_by_table.items())
                if isinstance(rows_by_table, dict)
                else list(rows_by_table)
            )
            if id(self) not in held and any(
                table == "memories" and any(r.get("supersedes") == old for r in rs)
                for table, rs in pairs
            ):
                held.add(id(self))
                barrier.wait(timeout=10)
            return super().insert(pairs)

    def compete(index):
        tool = MemoryTools(
            live_cfg,
            "factory-droid",
            project=tools.project,
            harness_session_id=str(uuid4()),
            client_factory=SynchronizedClient.from_config,
        )
        try:
            return tool.remember(f"competitor {index}", "fact", supersedes=old)
        except ToolError as exc:
            return exc
        finally:
            tool.close()

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(compete, range(2)))
    winners = [r for r in results if isinstance(r, dict)]
    losers = [r for r in results if isinstance(r, ToolError)]
    assert len(winners) == len(losers) == 1
    assert not winners[0]["queued"]
    assert "conflict" in str(losers[0])
    assert states(tools, old, winners[0]["memory_id"]) == ["superseded", "active"]
    assert tools.status()["spool_pending_lines"] == 0
    assert len(tools.recall("")["items"]) == 1


def test_failure_after_acceptance_rolls_back_every_write(live_cfg, tools):
    old = tools.remember("old", "fact")["memory_id"]
    attempted: list[str] = []

    class FailingInsertClient(MemoryClient):
        def insert(self, rows_by_table):
            pairs = (
                list(rows_by_table.items())
                if isinstance(rows_by_table, dict)
                else list(rows_by_table)
            )
            memory_rows = [rs for table, rs in pairs if table == "memories"]
            if memory_rows:
                new = memory_rows[0][0]["memory_id"]
                attempted.append(new)
                pairs.append(
                    (
                        "memory_sources",
                        [
                            {
                                "memory_id": new,
                                "event_id": str(uuid4()),
                                "relation": "supports",
                            }
                        ],
                    )
                )
            return super().insert(pairs)

    failing = MemoryTools(
        live_cfg,
        "factory-droid",
        project=tools.project,
        harness_session_id=str(uuid4()),
        client_factory=FailingInsertClient.from_config,
    )
    try:
        with pytest.raises(ToolError, match="foreign key"):
            failing.remember("failed replacement", "fact", supersedes=old)
    finally:
        failing.close()
    assert states(tools, old, attempted[0]) == ["active", None]
    _, rows = tools._client_or_raise().query(
        f"SELECT 1 FROM memory_replacements WHERE predecessor_id = '{old}'"
    )
    assert rows == []


def test_replay_lost_commit_ack_remains_pending_then_idempotent(down_cfg):
    tool = MemoryTools(down_cfg, "factory-droid", project="lost-ack")
    mid = tool.remember("queued original", "fact")["memory_id"]
    successor = tool.remember("queued correction", "fact", supersedes=mid)["memory_id"]
    server = MemoryServer(down_cfg, export_interval_hours=0)
    server.start()
    lost = False

    class LostAckClient(MemoryClient):
        def insert(self, rows_by_table):
            nonlocal lost
            super().insert(rows_by_table)
            if not lost:
                lost = True
                raise AgentMemoryError("synthetic lost commit acknowledgement")

    try:
        with pytest.raises(AgentMemoryError, match="lost commit"):
            replay_spool(down_cfg, client_factory=LostAckClient.from_config)
        assert Spool(down_cfg.spool_dir).pending()
        result = replay_spool(down_cfg)
        assert result.failed_lines == 0
        assert states(tool, mid, successor) == ["superseded", "active"]
        _, rows = tool._client_or_raise().query(
            f"SELECT 1 FROM memory_replacements WHERE predecessor_id = '{mid}'"
        )
        assert len(rows) == 1
    finally:
        tool.close()
        server.stop()


def test_merge_canonical_preserves_alias_sources_approval_and_valid_to(tools, human):
    end = (datetime.now(UTC) + timedelta(days=1)).isoformat()
    source = tools.recall("")["request_event_id"]
    incoming = tools.relate(
        "Alias", "owns", "Service", trust_level="tool", valid_to=end, source_event_ids=[source]
    )["memory_id"]
    human.review("approve", incoming, "verified")
    merged = tools.merge_entity("Alias", "Canonical", "same entity")
    canonical = merged["superseded"][0]["by"]
    _, rows = tools._client_or_raise().query(
        f"SELECT valid_to FROM memories WHERE memory_id = '{canonical}'"
    )
    assert rows[0][0] == datetime.fromisoformat(end)
    second = tools.relate("Other alias", "owns", "Service", source_event_ids=[source])
    tools.merge_entity("Other alias", "Canonical", "same again")
    item = tools.graph("Canonical")["items"][0]
    assert item["memory_id"] == canonical
    assert set(item["aliases"]) == {"Alias", "Other alias"}
    _, sources = tools._client_or_raise().query(
        f"SELECT event_id FROM memory_sources WHERE memory_id = '{canonical}'"
    )
    assert len(sources) == 5  # two writes, two merges, and the shared source
    assert states(tools, incoming, canonical, second["memory_id"]) == [
        "superseded",
        "active",
        "retired",
    ]


def test_replay_rejects_an_approval_from_an_agents_session(down_cfg):
    tool = MemoryTools(down_cfg, "factory-droid", project="forged")
    held = tool.remember("read from a tool", "fact", trust_level="tool")["memory_id"]
    doubted = tool.remember("an inference", "fact")["memory_id"]
    # What a process holding the agent's spool could append without the review tool.
    spooled = [
        tool.session.record(
            "memory_write",
            f"spooled-{action}",
            role="memory",
            action={"memory_id": mid, "action": action, "actor": "human", "reason": "looks right"},
        )
        for mid, action in ((held, "approve"), (doubted, "retire"))
    ]
    deliver(down_cfg, spooled, spool_only=True)
    server = MemoryServer(down_cfg, export_interval_hours=0)
    server.start()
    try:
        result = replay_spool(down_cfg)
        assert result.failed_lines == 1
        assert "only a human approves a memory" in result.errors[0]
        assert Spool(down_cfg.spool_dir).rejected()[0].lines == 1
        assert states(tool, held, doubted) == ["quarantined", "retired"]
        # A queued review is its session's agent's, whoever the record says asked.
        _, rows = tool._client_or_raise().query(
            "SELECT action, actor FROM memory_actions "
            f"WHERE memory_id IN ('{held}', '{doubted}') AND action IN ('approve', 'retire')"
        )
        assert rows == [("retire", "factory-droid")]
    finally:
        tool.close()
        server.stop()


def test_replay_dependencies_across_interleaved_session_files(down_cfg):
    first = reviewer(down_cfg)
    second = MemoryTools(down_cfg, "factory-droid", harness_session_id="second", project="shared")
    old = first.remember("cross-session original", "fact", scope="shared")["memory_id"]
    new = second.remember("cross-session correction", "fact", supersedes=old, trust_level="tool")[
        "memory_id"
    ]
    # Appending to the first file makes its mtime newer, and makes file-level
    # ordering cyclic even though the individual records have no cycle.
    first.review("approve", new, "approve the other session's correction")
    server = MemoryServer(down_cfg, export_interval_hours=0)
    server.start()
    try:
        result = replay_spool(down_cfg)
        assert result.failed_lines == 0
        assert states(first, old, new) == ["superseded", "active"]
        assert replay_spool(down_cfg).files == 0
    finally:
        first.close()
        second.close()
        server.stop()


def test_eight_concurrent_remember_and_relate_calls_all_land(live_cfg):
    rem_scope = f"concurrent-remember-{uuid4()}"
    count = 8
    rem_barrier = Barrier(count)

    def write_remember(index: int) -> tuple[dict, list[str]]:
        tool = MemoryTools(
            live_cfg, "factory-droid", project=rem_scope, harness_session_id=str(uuid4())
        )
        try:
            tool._client_or_raise()
            token = f"quartztoken{index}z"
            rem_barrier.wait(timeout=10)
            written = tool.remember(f"note {token} from agent {index}", "fact", scope=rem_scope)
            # Recall immediately after the write must find the memory when written directly.
            found = [item["memory_id"] for item in tool.recall(token, scopes=[rem_scope])["items"]]
            return written, found
        finally:
            tool.close()

    with ThreadPoolExecutor(max_workers=count) as pool:
        rem_results = list(pool.map(write_remember, range(count)))

    assert all(not r["queued"] for r, _ in rem_results)
    for written, found in rem_results:
        assert written["memory_id"] in found

    rem_checker = MemoryTools(
        live_cfg, "factory-droid", project=rem_scope, harness_session_id=str(uuid4())
    )
    try:
        _, rows = rem_checker._client_or_raise().query(
            f"SELECT count(*) FROM memories WHERE scope = {sql_literal(rem_scope)}"
        )
        assert rows[0][0] == count
    finally:
        rem_checker.close()

    rel_scope = f"concurrent-relate-{uuid4()}"
    rel_barrier = Barrier(count)

    def write_relate(index: int) -> dict:
        tool = MemoryTools(
            live_cfg, "factory-droid", project=rel_scope, harness_session_id=str(uuid4())
        )
        try:
            tool._client_or_raise()
            rel_barrier.wait(timeout=10)
            return tool.relate(f"worker{index}", "reads", f"bucket{index}", scope=rel_scope)
        finally:
            tool.close()

    with ThreadPoolExecutor(max_workers=count) as pool:
        rel_results = list(pool.map(write_relate, range(count)))

    assert all(not r["queued"] for r in rel_results)
    rel_checker = MemoryTools(
        live_cfg, "factory-droid", project=rel_scope, harness_session_id=str(uuid4())
    )
    try:
        for index, written in enumerate(rel_results):
            found = [
                item["memory_id"]
                for item in rel_checker.recall(f"bucket{index}", scopes=[rel_scope])["items"]
            ]
            assert written["memory_id"] in found
            assert rel_checker.graph(f"worker{index}", scopes=[rel_scope])["items"]
    finally:
        rel_checker.close()


def test_transaction_conflict_retries_dedupe_and_queues_when_exhausted(live_cfg, monkeypatch):
    dedupe_scope = f"conflict-dedupe-{uuid4()}"
    text = f"shared fact basaltword {uuid4()}"
    winner = MemoryTools(
        live_cfg, "factory-droid", project=dedupe_scope, harness_session_id=str(uuid4())
    )
    committed: list[dict] = []

    class LosingClient(MemoryClient):
        def insert(self, rows_by_table):
            pairs = (
                list(rows_by_table.items())
                if isinstance(rows_by_table, dict)
                else list(rows_by_table)
            )
            if not committed and any(t == "memories" for t, _ in pairs):
                committed.append(winner.remember(text, "fact", scope=dedupe_scope))
                raise duckdb.TransactionException("TransactionContext Error: Conflict on update!")
            return super().insert(pairs)

    loser = MemoryTools(
        live_cfg,
        "factory-droid",
        project=dedupe_scope,
        harness_session_id=str(uuid4()),
        client_factory=LosingClient.from_config,
    )
    try:
        winner._client_or_raise()
        loser._client_or_raise()
        second = loser.remember(text, "fact", scope=dedupe_scope)

        assert len(committed) == 1
        first = committed[0]
        assert not first["queued"]
        assert not first["deduplicated"]
        assert not second["queued"]
        assert second["deduplicated"]
        assert second["memory_id"] == first["memory_id"]
        _, rows = winner._client_or_raise().query(
            f"SELECT count(*) FROM memories WHERE scope = {sql_literal(dedupe_scope)}"
        )
        assert rows[0][0] == 1
        found = [
            item["memory_id"]
            for item in winner.recall("basaltword", scopes=[dedupe_scope])["items"]
        ]
        assert found == [first["memory_id"]]
    finally:
        winner.close()
        loser.close()

    queue_scope = f"conflict-queue-{uuid4()}"
    armed = False

    class AlwaysConflictClient(MemoryClient):
        def insert(self, rows_by_table):
            if armed:
                raise duckdb.TransactionException("TransactionContext Error: Conflict on update!")
            return super().insert(rows_by_table)

    tool = MemoryTools(
        live_cfg,
        "factory-droid",
        project=queue_scope,
        harness_session_id=str(uuid4()),
        client_factory=AlwaysConflictClient.from_config,
        conflict_retries=0,
    )
    try:
        tool._client_or_raise()
        armed = True
        try:
            rem = tool.remember("queued under contention feldspar", "fact", scope=queue_scope)
            rel = tool.relate("alpha-svc", "calls", "beta-svc", scope=queue_scope)
        finally:
            armed = False

        assert rem["queued"] is True
        assert rel["queued"] is True
        replayed = replay_spool(live_cfg)
        assert replayed.failed_lines == 0
        assert rem["memory_id"] in {
            item["memory_id"] for item in tool.recall("feldspar", scopes=[queue_scope])["items"]
        }
        assert rel["memory_id"] in {
            item["memory_id"] for item in tool.graph("alpha-svc", scopes=[queue_scope])["items"]
        }
    finally:
        tool.close()


def test_concurrent_queued_memory_replays_all_land(live_cfg):
    scope = f"concurrent-replay-{uuid4()}"
    count = 8
    barrier = Barrier(count)

    def write(index: int):
        with MemoryClient.from_config(live_cfg) as client:
            token = f"replaytoken{index}q"
            record = Record(
                agent_id="factory-droid",
                harness_session_id=f"{scope}-{index}",
                kind="memory_write",
                ts=now(),
                source_key=f"queued-{index}",
                content=f"queued lesson {token}",
                session=SessionInfo(project=scope),
                memory={
                    "content": f"queued lesson {token}",
                    "type": "fact",
                    "scope": scope,
                    "key": None,
                    "confidence": 0.7,
                    "importance": 0.5,
                    "trust_level": "agent",
                    "supersedes": None,
                    "metadata": None,
                },
            )
            barrier.wait(timeout=10)
            return Writer(client, live_cfg.blob_dir, Redactor()).write([record]), token

    with ThreadPoolExecutor(max_workers=count) as pool:
        results = list(pool.map(write, range(count)))

    assert all(wr.memories == 1 and not wr.rejected for wr, _ in results)
    checker = MemoryTools(live_cfg, "factory-droid", project=scope, harness_session_id=str(uuid4()))
    try:
        for _, token in results:
            assert checker.recall(token, scopes=[scope])["items"]
    finally:
        checker.close()


def test_concurrent_entity_merges_and_remembers_all_land(live_cfg):
    scope = f"concurrent-merge-{uuid4()}"
    merges = 4
    remembers = 4
    setup = MemoryTools(live_cfg, "factory-droid", project=scope, harness_session_id=str(uuid4()))
    try:
        for index in range(merges):
            setup.relate(f"alias{index}", "depends_on", f"core{index}", scope=scope)
    finally:
        setup.close()

    barrier = Barrier(merges + remembers)

    def run_merge(index: int) -> dict:
        tool = MemoryTools(
            live_cfg, "factory-droid", project=scope, harness_session_id=str(uuid4())
        )
        try:
            tool._client_or_raise()
            barrier.wait(timeout=10)
            return tool.merge_entity(f"alias{index}", f"canonical{index}", "rename", scopes=[scope])
        finally:
            tool.close()

    def run_remember(index: int) -> tuple[dict, str]:
        tool = MemoryTools(
            live_cfg, "factory-droid", project=scope, harness_session_id=str(uuid4())
        )
        try:
            tool._client_or_raise()
            token = f"alongsidemerge{index}x"
            barrier.wait(timeout=10)
            return tool.remember(f"fact {token}", "fact", scope=scope), token
        finally:
            tool.close()

    with ThreadPoolExecutor(max_workers=merges + remembers) as pool:
        merge_futs = [pool.submit(run_merge, i) for i in range(merges)]
        rem_futs = [pool.submit(run_remember, i) for i in range(remembers)]
        merge_results = [f.result() for f in merge_futs]
        rem_results = [f.result() for f in rem_futs]

    assert all(not r["degraded"] and len(r["superseded"]) == 1 for r in merge_results)
    assert all(not r["queued"] for r, _ in rem_results)
    checker = MemoryTools(live_cfg, "factory-droid", project=scope, harness_session_id=str(uuid4()))
    try:
        for index in range(merges):
            assert checker.graph(f"canonical{index}", scopes=[scope])["items"]
        for written, token in rem_results:
            found = [item["memory_id"] for item in checker.recall(token, scopes=[scope])["items"]]
            assert written["memory_id"] in found
    finally:
        checker.close()


def test_propose_rejects_terminal_successor_and_carry_approval_requires_active_source(tools):
    client = tools._client_or_raise()
    old = tools.remember("active predecessor", "fact")["memory_id"]
    retired = tools.remember("retired candidate", "fact")["memory_id"]
    tools.review("retire", retired, "terminal before proposal")
    source_event = tools.recall("")["request_event_id"]

    plan = LifecyclePlan(client)
    with pytest.raises(LifecycleError, match="is terminal"):
        plan.propose(
            old,
            retired,
            event_id=source_event,
            actor="factory-droid",
            session_id=None,
            reason="cannot propose retired successor",
        )

    quarantined = tools.relate("QNode", "owns", "QTarget", trust_level="tool")["memory_id"]
    assert states(tools, quarantined) == ["quarantined"]
    plan2 = LifecyclePlan(client)
    with pytest.raises(LifecycleError, match="requires an active source relation"):
        plan2.remember(
            {
                "memory_id": str(uuid4()),
                "scope": tools.project,
                "type": "fact",
                "key": f"rel:qnode:owns:qtarget:{uuid4()}",
                "content": "QNode owns QTarget",
                "content_hash": str(uuid4()),
                "trust_level": "tool",
                "created_at": datetime.now(UTC),
            },
            event_id=source_event,
            actor="factory-droid",
            sources=(),
            carry_approval_from=quarantined,
        )


def test_maintain_corrections_defers_competing_due_proposals_in_one_batch(down_cfg):
    server = MemoryServer(down_cfg, export_interval_hours=0)
    server.start()
    tool = MemoryTools(down_cfg, "factory-droid", project="competing-batch")
    try:
        old = ""
        first = ""
        second = ""
        due = datetime.now(UTC)
        for attempt, lead in enumerate((1.5, 5.0, 20.0, 80.0)):
            candidate_old = tool.remember(f"base fact {attempt}", "fact")["memory_id"]
            candidate_due = datetime.now(UTC) + timedelta(seconds=lead)
            p1 = tool.remember(
                f"competitor one {attempt}",
                "fact",
                supersedes=candidate_old,
                valid_from=candidate_due.isoformat(),
            )
            p2 = tool.remember(
                f"competitor two {attempt}",
                "fact",
                supersedes=candidate_old,
                valid_from=candidate_due.isoformat(),
            )
            if states(tool, candidate_old, p1["memory_id"], p2["memory_id"]) == [
                "active",
                "pending",
                "pending",
            ]:
                old = candidate_old
                first = p1["memory_id"]
                second = p2["memory_id"]
                due = candidate_due
                break
        else:
            raise AssertionError("failed to schedule two competing pending corrections")

        wait_until(due)
        client = tool._client_or_raise()
        _, due_rows = client.query(
            "SELECT count(*) FROM pending_memory_corrections "
            f"WHERE predecessor_id = {sql_literal(old)} AND due_at <= now()"
        )
        assert due_rows == [(2,)]
        # A single pass accepts one winner and defers the competing proposal for the same target.
        assert maintain_corrections(client, limit=128) == 1
        after_first = states(tool, old, first, second)
        assert after_first[0] == "superseded"
        assert sorted(after_first[1:]) == ["active", "pending"]
        assert maintain_corrections(client, limit=128) == 0
        assert len(tool.recall("")["items"]) == 1
        _, rows = client.query(
            f"SELECT count(*) FROM memory_replacements WHERE predecessor_id = {sql_literal(old)}"
        )
        assert rows == [(1,)]
        _, pending_rows = client.query(
            "SELECT count(*) FROM pending_memory_corrections "
            f"WHERE predecessor_id = {sql_literal(old)}"
        )
        assert pending_rows == [(0,)]
    finally:
        tool.close()
        server.stop()
