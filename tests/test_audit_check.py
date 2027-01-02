from __future__ import annotations

import hashlib
import json
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta

import duckdb
import pytest

from agent_memory.audit import check, legacy_preflight
from agent_memory.cli import main
from agent_memory.config import Config
from agent_memory.db import ALL_TABLES, available_migrations, open_direct
from agent_memory.mcp_server.tools import MemoryTools
from agent_memory.smoke import free_port, synthetic_chain
from tests.support import insert_rows, new_id

WHEN = datetime(2025, 1, 1, tzinfo=UTC)
PRIVATE = "private transcript sentinel password=do-not-print-this"


@pytest.fixture
def old_cfg(tmp_path) -> Config:
    """An actual 0001 database, without running today's migration runner."""
    cfg = Config(home=tmp_path / "old-schema", port=free_port())
    cfg.home.mkdir()
    with duckdb.connect(str(cfg.db_path)) as con:
        con.execute("LOAD fts")
        con.execute(
            "CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, name VARCHAR, "
            "checksum VARCHAR, applied_at TIMESTAMPTZ DEFAULT now())"
        )
        migration = next(m for m in available_migrations() if m.version == 1)
        con.execute(migration.sql)
        con.execute(
            "INSERT INTO schema_migrations (version, name, checksum) VALUES (?, ?, ?)",
            [migration.version, migration.name, migration.checksum],
        )
    return cfg


@pytest.fixture
def old_con(old_cfg) -> Iterator[duckdb.DuckDBPyConnection]:
    with open_direct(old_cfg.db_path) as con:
        yield con


@contextmanager
def rolled_back(con: duckdb.DuckDBPyConnection) -> Generator[None]:
    con.execute("BEGIN")
    try:
        yield
    finally:
        con.execute("ROLLBACK")


def memory(con, *, supersedes=None, trust="agent", created_at=WHEN, **extra) -> str:
    mid = new_id()
    insert_rows(
        con,
        {
            "memories": [
                {
                    "memory_id": mid,
                    "scope": "test",
                    "type": "fact",
                    "content": PRIVATE,
                    "content_hash": mid,
                    "trust_level": trust,
                    "supersedes": supersedes,
                    "created_at": created_at,
                    **extra,
                }
            ]
        },
    )
    return mid


def action(con, mid, name, at) -> str:
    aid = new_id()
    insert_rows(
        con,
        {
            "memory_actions": [
                {
                    "action_id": aid,
                    "memory_id": mid,
                    "action": name,
                    "actor": PRIVATE,
                    "reason": PRIVATE,
                    "created_at": at,
                }
            ]
        },
    )
    return aid


def codes(report) -> set[str]:
    return {f.code for f in report.findings}


def test_direct_audit_read_only_determinism_secrets_and_help(old_cfg, monkeypatch, capsys):
    with monkeypatch.context() as mp:
        mp.setenv("AGENT_MEMORY_HOST", "not-loopback")
        assert main(["audit", "check", "--help"]) == 0
    help_output = capsys.readouterr().out
    assert "--direct" in help_output
    assert "--json" in help_output

    before = hashlib.sha256(old_cfg.db_path.read_bytes()).hexdigest()
    argv = ["--home", str(old_cfg.home), "audit", "check", "--direct", "--json"]
    assert main(argv) == 0
    first = capsys.readouterr()
    report = json.loads(first.out)
    assert report["status"] == "clean"
    assert report["schema_versions"] == [1]
    assert report["findings"] == []
    assert main(argv) == 0
    assert capsys.readouterr().out == first.out
    assert hashlib.sha256(old_cfg.db_path.read_bytes()).hexdigest() == before
    assert sorted(p.name for p in old_cfg.home.iterdir()) == ["memory.duckdb"]

    # DuckDB allows concurrent read_only=True opens and refuses read_only=False while one is held.
    with open_direct(old_cfg.db_path, read_only=True):
        assert main(["--home", str(old_cfg.home), "audit", "check", "--direct"]) == 0
    assert "clean" in capsys.readouterr().out
    assert hashlib.sha256(old_cfg.db_path.read_bytes()).hexdigest() == before

    with open_direct(old_cfg.db_path) as con:
        predecessor = memory(con)
        memory(con, trust="tool", supersedes=predecessor, created_at=WHEN + timedelta(days=1))
    before_nonempty = hashlib.sha256(old_cfg.db_path.read_bytes()).hexdigest()
    assert main(["--home", str(old_cfg.home), "audit", "check", "--direct"]) == 1
    nonempty_out = capsys.readouterr()
    assert "legacy_acceptance_ambiguous" in nonempty_out.out
    assert PRIVATE not in nonempty_out.out + nonempty_out.err
    assert hashlib.sha256(old_cfg.db_path.read_bytes()).hexdigest() == before_nonempty


def test_audit_cli_exit_codes_for_warnings_findings_and_unknown_schema(old_cfg, tmp_path, capsys):
    with open_direct(old_cfg.db_path) as con:
        insert_rows(con, synthetic_chain([new_id() for _ in range(7)], WHEN))
    argv = ["--home", str(old_cfg.home), "audit", "check", "--direct", "--json"]
    assert main(argv) == 0
    report = json.loads(capsys.readouterr().out)
    assert (report["status"], report["exit_code"]) == ("warnings", 0)
    assert report["summary"]["errors"] == 0
    assert report["summary"]["warnings"] > 0

    assert main([*argv, "--strict"]) == 1
    strict = json.loads(capsys.readouterr().out)
    assert (strict["status"], strict["exit_code"]) == ("warnings", 1)
    assert strict["findings"] == report["findings"]

    assert main(argv[:-1]) == 0
    assert capsys.readouterr().out.startswith("audit: warnings (0 errors, ")

    with open_direct(old_cfg.db_path) as con:
        predecessor = memory(con)
        memory(con, trust="tool", supersedes=predecessor, created_at=WHEN + timedelta(days=1))
    empty = Config(home=tmp_path / "empty")
    empty.home.mkdir()
    duckdb.connect(str(empty.db_path)).close()
    for home, code, status in ((old_cfg.home, 1, "findings"), (empty.home, 2, "error")):
        for flags in ([], ["--strict"]):
            assert (
                main(["--home", str(home), "audit", "check", "--direct", "--json", *flags]) == code
            )
            checked = json.loads(capsys.readouterr().out)
            assert (checked["status"], checked["exit_code"]) == (status, code)
            if home == empty.home:
                assert "schema_missing_columns" in {f["code"] for f in checked["findings"]}


def test_cli_connection_and_unreachable_server_errors_are_structured_and_safe(
    down_cfg, tmp_path, monkeypatch, capsys
):
    with monkeypatch.context() as mp:
        mp.setenv("AGENT_MEMORY_HOST", PRIVATE)
        code = main(["--home", str(tmp_path / "absent"), "audit", "check", "--json"])
    output = capsys.readouterr()
    assert code == 2
    report = json.loads(output.out)
    assert report["status"] == "error"
    assert report["findings"][0]["code"] == "audit_read_failed"
    assert PRIVATE not in output.out + output.err
    assert not (tmp_path / "absent").exists()

    assert down_cfg.db_path.exists()
    argv = ["--home", str(down_cfg.home), "--port", str(down_cfg.port), "audit", "check", "--json"]
    assert main(argv) == 2
    down_out = capsys.readouterr()
    down_report = json.loads(down_out.out)
    assert down_report["status"] == "error"
    assert down_report["findings"][0]["code"] == "audit_read_failed"
    assert down_cfg.read_token() not in down_out.out + down_out.err


def test_legacy_preflight_valid_acceptances_tool_approval_and_transaction_ownership(old_con):
    old_con.execute("BEGIN")
    tx_pred = memory(old_con)
    memory(old_con, supersedes=tx_pred, created_at=WHEN + timedelta(days=1))
    assert len(legacy_preflight(old_con).acceptances) == 1
    old_con.execute("ROLLBACK")
    assert old_con.execute("SELECT count(*) FROM memories").fetchone() == (0,)

    with rolled_back(old_con):
        predecessor = memory(old_con)
        replacement = memory(old_con, supersedes=predecessor, created_at=WHEN + timedelta(days=1))
        # Later quarantine, expiry, or retirement must not erase a historical acceptance.
        action(old_con, replacement, "quarantine", WHEN + timedelta(days=2))
        action(old_con, replacement, "retire", WHEN + timedelta(days=3))
        result = legacy_preflight(old_con)
        assert result.ok
        assert len(result.acceptances) == 1
        accepted = result.acceptances[0]
        assert (accepted.predecessor_id, accepted.replacement_id) == (predecessor, replacement)
        assert accepted.method == "trusted_at_creation"
        assert accepted.evidence_action_id is None
        assert accepted.accepted_at == WHEN + timedelta(days=1)
        assert "legacy_acceptance_ambiguous" not in codes(check(old_con))

    with rolled_back(old_con):
        tool_pred = memory(old_con)
        tool_repl = memory(
            old_con, supersedes=tool_pred, trust="tool", created_at=WHEN + timedelta(days=1)
        )
        action(old_con, tool_repl, "confirm", WHEN + timedelta(days=2))
        before = legacy_preflight(old_con)
        assert not before.ok
        assert before.acceptances == ()
        assert "legacy_acceptance_ambiguous" in {f.code for f in before.blockers}
        approval = action(old_con, tool_repl, "approve", WHEN + timedelta(days=3))
        after = legacy_preflight(old_con)
        assert after.ok
        assert after.acceptances[0].method == "explicit_approval"
        assert after.acceptances[0].evidence_action_id == approval
        assert after.acceptances[0].accepted_at == WHEN + timedelta(days=3)

    with rolled_back(old_con):
        bound_pred = memory(old_con)
        bound_repl = memory(
            old_con,
            supersedes=bound_pred,
            trust="tool",
            created_at=WHEN + timedelta(days=1),
            valid_from=WHEN + timedelta(days=3),
            valid_to=WHEN + timedelta(days=5),
        )
        action(old_con, bound_repl, "approve", WHEN + timedelta(days=2))
        assert not legacy_preflight(old_con).ok
        evidence = action(old_con, bound_repl, "approve", WHEN + timedelta(days=3))
        bound_res = legacy_preflight(old_con)
        assert bound_res.ok
        assert bound_res.acceptances[0].evidence_action_id == evidence
        assert bound_res.acceptances[0].accepted_at == WHEN + timedelta(days=3)


def test_legacy_preflight_validity_intervals_and_ineligible_replacements(old_con):
    for extra in (
        {"valid_from": WHEN + timedelta(days=5)},
        {"expires_at": WHEN + timedelta(hours=12)},
        {"valid_to": WHEN + timedelta(hours=12)},
    ):
        with rolled_back(old_con):
            predecessor = memory(old_con)
            replacement = memory(
                old_con, supersedes=predecessor, created_at=WHEN + timedelta(days=1), **extra
            )
            action(old_con, replacement, "approve", WHEN + timedelta(days=2))
            preflight = legacy_preflight(old_con)
            assert not preflight.ok
            assert not preflight.acceptances

    for bound in ("valid_to", "expires_at"):
        with rolled_back(old_con):
            mid = memory(old_con, valid_from=WHEN, **{bound: WHEN})
            report = check(old_con)
            assert "invalid_validity_interval" in codes(report)
            assert mid in {f.entity_id for f in report.findings}
            assert not legacy_preflight(old_con).ok

    with rolled_back(old_con):
        memory(old_con, valid_to=WHEN - timedelta(days=1))
        assert "invalid_validity_interval" not in codes(check(old_con))


def test_legacy_preflight_stale_cross_scope_multiple_and_cyclic_blockers(old_con):
    for review in ("retire", "quarantine"):
        with rolled_back(old_con):
            predecessor = memory(old_con)
            action(old_con, predecessor, review, WHEN + timedelta(hours=1))
            replacement = memory(
                old_con, supersedes=predecessor, created_at=WHEN + timedelta(days=1)
            )
            report = legacy_preflight(old_con)
            assert not report.ok
            assert not report.acceptances
            assert any(
                f.code == "legacy_replacement_stale" and f.entity_id == replacement
                for f in report.blockers
            )

    for bound in ("valid_to", "expires_at"):
        with rolled_back(old_con):
            predecessor = memory(old_con, **{bound: WHEN + timedelta(days=1)})
            memory(old_con, supersedes=predecessor, created_at=WHEN + timedelta(days=1))
            closed = legacy_preflight(old_con)
            assert not closed.acceptances
            assert "legacy_replacement_stale" in {f.code for f in closed.blockers}

    with rolled_back(old_con):
        predecessor = memory(old_con)
        memory(old_con, supersedes=predecessor, scope="other", created_at=WHEN + timedelta(days=1))
        memory(old_con, supersedes=predecessor, created_at=WHEN + timedelta(days=2))
        result = legacy_preflight(old_con)
        assert not result.acceptances
        assert {"legacy_replacement_cross_scope", "legacy_replacement_multiple"} <= {
            f.code for f in result.blockers
        }

    # Normal FKs prevent cycles; a damaged/imported old schema must still be diagnosable.
    with duckdb.connect(":memory:") as damaged:
        columns = old_con.execute("DESCRIBE memories").fetchall()
        definitions = ", ".join(f'"{r[0]}" {r[1]}' for r in columns)
        damaged.execute(f"CREATE TABLE memories ({definitions})")
        damaged.execute(
            "CREATE TABLE memory_actions (action_id UUID, memory_id UUID, action VARCHAR, "
            "created_at TIMESTAMPTZ)"
        )
        first, second = new_id(), new_id()
        insert_rows(
            damaged,
            {
                "memories": [
                    {
                        "memory_id": mid,
                        "scope": "test",
                        "trust_level": "agent",
                        "supersedes": other,
                        "created_at": WHEN,
                    }
                    for mid, other in [(first, second), (second, first)]
                ]
            },
        )
        cyclic = legacy_preflight(damaged)
    assert not cyclic.acceptances
    assert "legacy_replacement_cycle" in {f.code for f in cyclic.blockers}


def test_legacy_preflight_review_ordering_backdating_and_same_time_ties(old_con):
    with rolled_back(old_con):
        predecessor = memory(old_con, trust="tool")
        action(old_con, predecessor, "approve", WHEN + timedelta(days=1))
        memory(old_con, supersedes=predecessor, created_at=WHEN + timedelta(days=1))
        same_time = legacy_preflight(old_con)
        assert not same_time.ok
        assert not same_time.acceptances
        assert "legacy_review_order_ambiguous" in {f.code for f in same_time.blockers}

    with rolled_back(old_con):
        predecessor = memory(old_con, trust="tool")
        action(old_con, predecessor, "approve", WHEN - timedelta(days=1))
        memory(old_con, supersedes=predecessor, created_at=WHEN + timedelta(days=1))
        backdated = legacy_preflight(old_con)
        assert not backdated.acceptances
        assert "legacy_review_before_creation" in {f.code for f in backdated.blockers}

    for last_review in ("approve", "quarantine"):
        with rolled_back(old_con):
            predecessor = memory(old_con)
            replacement = memory(
                old_con, trust="tool", supersedes=predecessor, created_at=WHEN + timedelta(days=1)
            )
            first_review = "quarantine" if last_review == "approve" else "approve"
            first_id = action(old_con, replacement, first_review, WHEN + timedelta(days=2))
            last_id = action(old_con, replacement, last_review, WHEN + timedelta(days=2))
            rowid_res = legacy_preflight(old_con)
            # Approval proves historical acceptance even if a later same-time review withdraws it.
            assert rowid_res.ok
            assert rowid_res.acceptances[0].evidence_action_id == (
                last_id if last_review == "approve" else first_id
            )

    with rolled_back(old_con):
        predecessor = memory(old_con, trust="tool")
        replacement = memory(
            old_con, supersedes=predecessor, trust="tool", created_at=WHEN + timedelta(days=1)
        )
        action(old_con, predecessor, "approve", WHEN + timedelta(days=2))
        approval = action(old_con, replacement, "approve", WHEN + timedelta(days=2))
        action(old_con, predecessor, "quarantine", WHEN + timedelta(days=2))
        ordered = legacy_preflight(old_con)
        assert ordered.ok
        assert ordered.acceptances[0].evidence_action_id == approval

    with rolled_back(old_con):
        predecessor = memory(old_con)
        at = WHEN + timedelta(days=1)
        replacement = memory(old_con, supersedes=predecessor, trust="tool", created_at=at)
        earliest = action(old_con, replacement, "approve", at)
        action(old_con, predecessor, "quarantine", at)
        action(old_con, replacement, "approve", at)
        earliest_res = legacy_preflight(old_con)
        assert earliest_res.ok
        assert earliest_res.acceptances[0].evidence_action_id == earliest


def test_old_schema_capture_attribution_thinking_and_additive_introspection(old_con):
    with rolled_back(old_con):
        ids = [new_id() for _ in range(7)]
        rows = synthetic_chain(ids, WHEN, content=PRIVATE)
        rows["sessions"][0]["metadata"] = {"verified": True, "secret": PRIVATE}
        rows["events"][2]["payload"] = {"placeholder": True, "private": PRIVATE}
        # Even nonempty content does not resolve the explicit payload marker.
        rows["events"][2]["content"] = PRIVATE
        insert_rows(old_con, rows)
        report = check(old_con)
        assert {
            "capture_full_unverified",
            "capture_missing_assistant",
            "cite_placeholder_unresolved",
            "retrieval_missing_attribution",
        } <= codes(report)
        assert PRIVATE not in json.dumps(report.to_dict())
        assert ids[3] in {f.entity_id for f in report.findings}
        assert ids[6] in {f.entity_id for f in report.findings}

    with rolled_back(old_con):
        sid, eid = new_id(), new_id()
        insert_rows(
            old_con,
            {
                "sessions": [
                    {
                        "session_id": sid,
                        "agent_id": "mistral-vibe",
                        "started_at": WHEN,
                        "capture_completeness": "partial",
                    }
                ],
                "events": [
                    {
                        "event_id": eid,
                        "session_id": sid,
                        "seq": 400,  # Best-effort sequence numbers are not coverage proof.
                        "kind": "tool_result",
                        "ts": WHEN,
                        "content": PRIVATE,
                    }
                ],
            },
        )
        partial_report = check(old_con)
        assert {"capture_partial", "capture_tool_result_unlinked"} <= codes(partial_report)
        assert not any("sequence" in code for code in codes(partial_report))

    with rolled_back(old_con):
        ids = [new_id() for _ in range(7)]
        insert_rows(old_con, synthetic_chain(ids, WHEN))
        real_report = check(old_con)
        assert "retrieval_missing_attribution" not in codes(real_report)
        assert "cite_placeholder_unresolved" not in codes(real_report)
        assert "capture_full_unverified" in codes(real_report)

    with rolled_back(old_con):
        thinking_rows = synthetic_chain([new_id() for _ in range(7)], WHEN)
        thinking_rows["events"][2]["payload"] = {"part": "thinking"}
        insert_rows(old_con, thinking_rows)
        assert {"capture_missing_assistant", "retrieval_missing_attribution"} <= codes(
            check(old_con)
        )

    old_con.execute("ALTER TABLE memories ADD COLUMN extra_audit_metadata VARIANT")
    old_con.execute("CREATE TABLE future_audit_table (private_text VARCHAR)")
    old_con.execute("INSERT INTO future_audit_table VALUES (?)", [PRIVATE])
    old_con.execute("INSERT INTO schema_migrations (version, name) VALUES (9999, 'future')")
    additive_report = check(old_con)
    assert additive_report.schema_versions == (1, 9999)
    assert additive_report.exit_code() == 0
    assert PRIVATE not in json.dumps(additive_report.to_dict())


def test_old_schema_retrieval_attribution_cli_recalls_cross_session_and_counts(old_con):
    with rolled_back(old_con):
        sid, rid = new_id(), new_id()
        insert_rows(
            old_con,
            {
                "sessions": [
                    {
                        "session_id": sid,
                        "agent_id": "mistral-vibe",
                        "started_at": WHEN,
                        "capture_completeness": "partial",
                    }
                ],
                "retrievals": [
                    {"retrieval_id": rid, "session_id": sid, "strategy": "recent_v1", "returned": 0}
                ],
            },
        )
        assert {"retrieval_missing_attribution", "retrieval_request_missing"} <= codes(
            check(old_con)
        )

    with rolled_back(old_con):
        # A person at the `mem` CLI reads and never answers, so nothing can cite the recall.
        recalls = {}
        for agent in ("human", "factory-droid"):
            sid, eid, rid = new_id(), new_id(), new_id()
            recalls[agent] = rid
            insert_rows(
                old_con,
                {
                    "sessions": [
                        {
                            "session_id": sid,
                            "agent_id": agent,
                            "started_at": WHEN,
                            "capture_completeness": "partial",
                        }
                    ],
                    "events": [
                        {
                            "event_id": eid,
                            "session_id": sid,
                            "seq": 0,
                            "kind": "memory_recall",
                            "role": "memory",
                            "ts": WHEN,
                        }
                    ],
                    "retrievals": [
                        {
                            "retrieval_id": rid,
                            "session_id": sid,
                            "request_event_id": eid,
                            "strategy": "graph_hop_v1",
                            "returned": 0,
                        }
                    ],
                },
            )
        uncited = {
            f.entity_id
            for f in check(old_con).findings
            if f.code == "retrieval_missing_attribution"
        }
        assert uncited == {recalls["factory-droid"]}

    with rolled_back(old_con):
        first, second = [[new_id() for _ in range(7)] for _ in range(2)]
        rows = synthetic_chain(first, WHEN)
        rows.pop("context_links")
        insert_rows(old_con, rows)
        insert_rows(old_con, synthetic_chain(second, WHEN))
        insert_rows(
            old_con,
            {
                "context_links": [
                    {
                        "answer_event_id": second[3],
                        "link_type": "retrieval",
                        "retrieval_id": first[6],
                    }
                ]
            },
        )
        missing = {
            f.entity_id
            for f in check(old_con).findings
            if f.code == "retrieval_missing_attribution"
        }
        assert first[6] in missing
        assert second[6] not in missing

    with rolled_back(old_con):
        ids = [new_id() for _ in range(7)]
        count_rows = synthetic_chain(ids, WHEN)
        count_rows["retrievals"][0]["returned"] = 2
        count_rows["retrieval_items"][0]["status_at_recall"] = None
        insert_rows(old_con, count_rows)
        assert {"retrieval_item_count_mismatch", "retrieval_status_missing"} <= codes(
            check(old_con)
        )


def test_quack_audit_read_only_mcp_placeholder_and_cli_graph_recalls(
    live_cfg, live_client, monkeypatch, capsys
):
    ids = [new_id() for _ in range(7)]
    live_client.insert(synthetic_chain(ids, WHEN, content=PRIVATE))
    counts_before = {
        table: live_client.query(f"SELECT count(*) FROM {table}")[1][0][0] for table in ALL_TABLES
    }
    base = ["--home", str(live_cfg.home), "--port", str(live_cfg.port)]
    # The live server holds the database lock; any direct open would fail with ConnectionException.
    code = main([*base, "audit", "check", "--json"])
    output = capsys.readouterr()
    assert code == 0
    report = json.loads(output.out)
    assert report["status"] == "warnings"
    assert PRIVATE not in output.out + output.err
    assert "capture_full_unverified" in {f["code"] for f in report["findings"]}
    counts_after = {
        table: live_client.query(f"SELECT count(*) FROM {table}")[1][0][0] for table in ALL_TABLES
    }
    assert counts_after == counts_before

    tools = MemoryTools(live_cfg, "factory-droid", harness_session_id=new_id(), project="test")
    try:
        recalled = tools.recall("", scopes=["test-audit-no-memories"])
        assert not recalled["degraded"]
        cited = tools.cite(retrieval_id=recalled["retrieval_id"])
        assert not cited["degraded"]
    finally:
        tools.close()
    assert main([*base, "audit", "check", "--strict", "--json"]) == 1
    mcp_report = json.loads(capsys.readouterr().out)
    assert any(
        f["code"] == "cite_placeholder_unresolved" and f["entity_id"] == cited["answer_event_id"]
        for f in mcp_report["findings"]
    )
    assert any(
        f["code"] == "retrieval_missing_attribution" and f["entity_id"] == recalled["retrieval_id"]
        for f in mcp_report["findings"]
    )

    with monkeypatch.context() as mp:
        for var in ("AGENT_MEMORY_HOME", "AGENT_MEMORY_HOST", "AGENT_MEMORY_PORT"):
            mp.delenv(var, raising=False)
        assert main([*base, "graph", "entities", "--scope", "audit-cli"]) == 0
        assert main([*base, "graph", "show", "nobody", "--scope", "audit-cli"]) == 0
        assert main([*base, "graph", "entities", "--scope", "audit-cli", "--agent", "amp"]) == 0
        capsys.readouterr()
        _, rows = live_client.query(
            "SELECT s.agent_id, r.retrieval_id::VARCHAR FROM retrievals r "
            "JOIN sessions s USING (session_id) WHERE list_contains(r.scopes, 'audit-cli')"
        )
        by_person = {rid for agent, rid in rows if agent == "human"}
        for_agent = {rid for agent, rid in rows if agent == "amp"}
        assert (len(by_person), len(for_agent)) == (2, 1)

        assert main([*base, "audit", "check", "--strict", "--json"]) == 1
        uncited = {
            f["entity_id"]
            for f in json.loads(capsys.readouterr().out)["findings"]
            if f["code"] == "retrieval_missing_attribution"
        }
        assert not by_person & uncited
        assert for_agent <= uncited


def test_migrated_schema_answer_bindings_and_native_proposals(con):
    with rolled_back(con):
        ids = [new_id() for _ in range(7)]
        placeholder = new_id()
        rows = synthetic_chain(ids, WHEN)
        rows["events"].append(
            {
                "event_id": placeholder,
                "session_id": ids[0],
                "kind": "assistant_msg",
                "payload": {"placeholder": True},
                "ts": WHEN,
                "seq": 8,
            }
        )
        for link in rows["context_links"]:
            link["answer_event_id"] = placeholder
        insert_rows(con, rows)
        binding = new_id()
        insert_rows(
            con,
            {
                "answer_bindings": [
                    {
                        "binding_id": binding,
                        "placeholder_event_id": placeholder,
                        "answer_event_id": ids[3],
                        "root_placeholder_id": placeholder,
                        "evidence": {"private": PRIVATE},
                        "resolution_method": "manual",
                        "reason_code": "synthetic",
                    }
                ]
            },
        )
        report = check(con)
        assert "cite_placeholder_unresolved" not in codes(report)
        assert "retrieval_missing_attribution" not in codes(report)
        assert PRIVATE not in json.dumps(report.to_dict())
        insert_rows(
            con,
            {
                "answer_bindings": [
                    {
                        "binding_id": new_id(),
                        "placeholder_event_id": placeholder,
                        "answer_event_id": None,
                        "supersedes_binding_id": binding,
                        "evidence": {},
                        "resolution_method": "manual",
                        "reason_code": "withdrawn",
                    }
                ]
            },
        )
        assert {"cite_placeholder_unresolved", "retrieval_missing_attribution"} <= codes(check(con))

    for trust in ("tool", "agent"):
        with rolled_back(con):
            ids = [new_id() for _ in range(7)]
            insert_rows(con, synthetic_chain(ids, WHEN))
            successor = memory(
                con, trust=trust, supersedes=ids[5], scope="global", created_at=datetime.now(UTC)
            )
            assert "legacy_acceptance_ambiguous" in codes(check(con))
            insert_rows(
                con,
                {
                    "memory_actions": [
                        {
                            "action_id": new_id(),
                            "memory_id": successor,
                            "related_memory_id": ids[5],
                            "event_id": ids[2],
                            "action": "propose_correction",
                            "actor": PRIVATE,
                        }
                    ]
                },
            )
            native_report = check(con)
            assert "legacy_acceptance_ambiguous" not in codes(native_report)
            assert native_report.legacy_acceptances == ()
            assert not any(f.severity == "error" for f in native_report.findings)


def test_migrated_schema_verified_coverage_and_observation_diagnostics(con):
    for start_gap in (False, True):
        with rolled_back(con):
            ids = [new_id() for _ in range(7)]
            insert_rows(con, synthetic_chain(ids, WHEN))
            insert_rows(
                con,
                {
                    "capture_observations": [
                        {
                            "observation_id": new_id(),
                            "session_id": ids[0],
                            "source_mode": "supported_capture",
                            "adapter_version": "test",
                            "policy_version": "test",
                            "source_fingerprint": "synthetic",
                            "covered_from": WHEN + timedelta(seconds=int(start_gap)),
                            "covered_through": WHEN + timedelta(minutes=1),
                            "parse_errors": [],
                            "exclusions": [],
                            "complete_supported": True,
                        }
                    ]
                },
            )
            report = check(con)
            assert ("capture_full_unverified" in codes(report)) == start_gap
            assert ("capture_coverage_gap" in codes(report)) == start_gap

            if not start_gap:
                # The row is written with the first record the ledger received of the session, and a
                # record received later can be earlier. The session then began before its row says.
                before = {
                    "event_id": new_id(),
                    "session_id": ids[0],
                    "seq": 0,
                    "kind": "session_start",
                }
                insert_rows(
                    con,
                    {"events": [{**before, "role": "harness", "ts": WHEN - timedelta(hours=1)}]},
                )
                assert {"capture_full_unverified", "capture_coverage_gap"} <= codes(check(con))

    with rolled_back(con):
        ids = [new_id() for _ in range(7)]
        insert_rows(con, synthetic_chain(ids, WHEN))
        insert_rows(
            con,
            {
                "capture_observations": [
                    {
                        "observation_id": new_id(),
                        "session_id": ids[0],
                        "source_mode": "transcript_import",
                        "adapter_version": "test",
                        "policy_version": "test",
                        "source_fingerprint": PRIVATE,
                        "covered_from": WHEN,
                        "covered_through": WHEN,
                        "parse_errors": [PRIVATE],
                        "exclusions": [PRIVATE],
                    }
                ]
            },
        )
        diag_report = check(con)
        assert {"capture_coverage_gap", "capture_parse_errors", "capture_exclusions"} <= codes(
            diag_report
        )
        assert PRIVATE not in json.dumps(diag_report.to_dict())


def test_migrated_schema_event_retrieval_counts_and_invalid_request(con):
    with rolled_back(con):
        ids = [new_id() for _ in range(7)]
        rows = synthetic_chain(ids, WHEN)
        rows.pop("retrieval_items")
        rows["retrievals"][0]["strategy"] = "event_text_v1"
        rows["retrievals"][0]["returned"] = 1
        rows["retrieval_event_items"] = [
            {
                "retrieval_id": ids[6],
                "rank": 1,
                "event_id": ids[1],
                "score": 1.5,
                "score_components": {"is_match": 1.0},
                "injected": True,
            }
        ]
        insert_rows(con, rows)
        assert "retrieval_item_count_mismatch" not in codes(check(con))

        # A second event retrieval whose returned count disagrees with injected rows is diagnosed.
        rid2 = new_id()
        insert_rows(
            con,
            {
                "retrievals": [
                    {
                        "retrieval_id": rid2,
                        "session_id": ids[0],
                        "request_event_id": ids[2],
                        "query_text": "bad count",
                        "scopes": ["global"],
                        "strategy": "event_text_v1",
                        "candidates": 1,
                        "returned": 2,
                    }
                ],
                "retrieval_event_items": [
                    {
                        "retrieval_id": rid2,
                        "rank": 1,
                        "event_id": ids[1],
                        "score": 1.0,
                        "score_components": {"is_match": 1.0},
                        "injected": True,
                    }
                ],
            },
        )
        assert "retrieval_item_count_mismatch" in codes(check(con))

    with rolled_back(con):
        ids = [new_id() for _ in range(7)]
        insert_rows(con, synthetic_chain(ids, WHEN))
        bad_ret = new_id()
        insert_rows(
            con,
            {
                "retrievals": [
                    {
                        "retrieval_id": bad_ret,
                        "session_id": ids[0],
                        "request_event_id": ids[1],  # user_msg instead of memory_recall
                        "query_text": "bad request kind",
                        "scopes": ["global"],
                        "strategy": "recent_v1",
                        "candidates": 0,
                        "returned": 0,
                    }
                ]
            },
        )
        report = check(con)
        invalid = [f.entity_id for f in report.findings if f.code == "retrieval_request_invalid"]
        assert invalid == [bad_ret]


def test_migrated_schema_replacement_integrity_findings_on_damaged_db(con, tmp_path, capsys):
    # Clone the migrated schema's table definitions into a damaged DB without triggers/FKs so
    # post-0002 replacement corruption diagnostics are exercised end-to-end through audit.check
    # and `mem audit check --direct --json`.
    damaged_home = tmp_path / "damaged-migrated"
    damaged_home.mkdir()
    damaged_cfg = Config(home=damaged_home, port=free_port())
    tables = (
        "schema_migrations",
        "sessions",
        "events",
        "memories",
        "memory_actions",
        "memory_replacements",
        "retrievals",
        "retrieval_items",
        "context_links",
        "answer_bindings",
    )
    with duckdb.connect(str(damaged_cfg.db_path)) as damaged:
        for table in tables:
            cols = con.execute(f"DESCRIBE {table}").fetchall()
            col_defs = ", ".join(f'"{r[0]}" {r[1]}' for r in cols)
            damaged.execute(f"CREATE TABLE {table} ({col_defs})")
        damaged.execute(
            "CREATE VIEW effective_answer_bindings AS "
            "SELECT binding_id, placeholder_event_id, answer_event_id "
            "FROM answer_bindings"
        )
        damaged.execute(
            "INSERT INTO schema_migrations (version, name) VALUES (1, 'init'), (2, 'lc')"
        )

        scope_a = new_id()
        scope_b = new_id()
        missing_pred = new_id()
        orphan_succ = new_id()
        cyc_a = new_id()
        cyc_b = new_id()
        no_prop_pred = new_id()
        no_prop_succ = new_id()
        bad_interval = new_id()
        bad_sid = new_id()
        bad_user_ev = new_id()
        bad_placeholder = new_id()
        bad_binding = new_id()

        def mem(mid: str, scope: str = "test", **extra) -> dict:
            return {
                "memory_id": mid,
                "scope": scope,
                "type": "fact",
                "content": PRIVATE,
                "content_hash": mid,
                "trust_level": "agent",
                "created_at": WHEN,
                **extra,
            }

        insert_rows(
            damaged,
            {
                "memories": [
                    mem(scope_a, scope="alpha"),
                    mem(scope_b, scope="beta"),
                    mem(orphan_succ, scope="alpha"),
                    mem(cyc_a, scope="alpha"),
                    mem(cyc_b, scope="alpha"),
                    mem(no_prop_pred, scope="alpha"),
                    mem(no_prop_succ, scope="alpha"),
                    mem(bad_interval, scope="alpha", valid_from=WHEN, expires_at=WHEN),
                ],
                "memory_actions": [
                    # Missing predecessor endpoint
                    {
                        "action_id": new_id(),
                        "memory_id": orphan_succ,
                        "related_memory_id": missing_pred,
                        "action": "propose_correction",
                        "actor": "test",
                        "created_at": WHEN,
                    },
                    # Cross-scope proposal
                    {
                        "action_id": new_id(),
                        "memory_id": scope_b,
                        "related_memory_id": scope_a,
                        "action": "propose_correction",
                        "actor": "test",
                        "created_at": WHEN,
                    },
                    # Proposals for cycle edges (with evidence)
                    {
                        "action_id": new_id(),
                        "memory_id": cyc_b,
                        "related_memory_id": cyc_a,
                        "action": "propose_correction",
                        "actor": "test",
                        "created_at": WHEN,
                    },
                    {
                        "action_id": new_id(),
                        "memory_id": cyc_a,
                        "related_memory_id": cyc_b,
                        "action": "propose_correction",
                        "actor": "test",
                        "created_at": WHEN,
                    },
                ],
                "memory_replacements": [
                    # Missing proposal and missing evidence
                    {
                        "predecessor_id": no_prop_pred,
                        "successor_id": no_prop_succ,
                        "proposal_id": new_id(),
                        "evidence_action_id": None,
                        "evidence_event_id": None,
                        "method": "trust_default",
                    },
                    # Replacement cycle cyc_a <-> cyc_b
                    {
                        "predecessor_id": cyc_a,
                        "successor_id": cyc_b,
                        "proposal_id": new_id(),
                        "evidence_action_id": new_id(),
                        "evidence_event_id": None,
                        "method": "approval",
                    },
                    {
                        "predecessor_id": cyc_b,
                        "successor_id": cyc_a,
                        "proposal_id": new_id(),
                        "evidence_action_id": new_id(),
                        "evidence_event_id": None,
                        "method": "approval",
                    },
                ],
                "sessions": [
                    {
                        "session_id": bad_sid,
                        "agent_id": "factory-droid",
                        "capture_completeness": "partial",
                        "started_at": WHEN,
                    }
                ],
                "events": [
                    {
                        "event_id": bad_user_ev,
                        "session_id": bad_sid,
                        "seq": 1,
                        "kind": "user_msg",
                        "ts": WHEN,
                    },
                    {
                        "event_id": bad_placeholder,
                        "session_id": bad_sid,
                        "seq": 2,
                        "kind": "assistant_msg",
                        "payload": {"placeholder": True},
                        "ts": WHEN,
                    },
                ],
                "answer_bindings": [
                    {
                        "binding_id": bad_binding,
                        "placeholder_event_id": bad_placeholder,
                        "answer_event_id": bad_user_ev,
                        "root_placeholder_id": bad_placeholder,
                        "evidence": {},
                        "resolution_method": "manual",
                        "reason_code": "corrupted-target",
                    }
                ],
            },
        )
        direct_report = check(damaged)

    expected = {
        "invalid_validity_interval",
        "replacement_endpoint_missing",
        "replacement_cross_scope",
        "replacement_proposal_missing",
        "replacement_evidence_missing",
        "replacement_cycle",
        "answer_binding_invalid",
    }
    assert expected <= codes(direct_report)
    assert PRIVATE not in json.dumps(direct_report.to_dict())

    code = main(["--home", str(damaged_cfg.home), "audit", "check", "--direct", "--json"])
    assert code == 1
    cli_report = json.loads(capsys.readouterr().out)
    assert cli_report["status"] == "findings"
    assert expected <= {f["code"] for f in cli_report["findings"]}
