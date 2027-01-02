"""Tests for usefulness recall and citation accounting (MEM-19)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

from agent_memory.config import Config
from agent_memory.db import MemoryServer, initialize_home, open_direct
from agent_memory.mcp_server import (
    RAW_EVENT_RAG_INSTRUCTIONS,
    RAW_EVENT_RAG_TOOL_NAMES,
    MemoryTools,
)
from agent_memory.smoke import free_port
from agent_memory.usefulness import (
    HarnessInvocation,
    HarnessResult,
    ScriptedHarnessAdapter,
    TrialConfig,
    TrialLedgerBaseline,
    account_trial_recall,
    capture_trial_baseline,
    run_trial,
)


def _git(repo: Path, *args: str) -> str:
    env = os.environ.copy()
    env.update(
        {
            "GIT_AUTHOR_NAME": "Test Author",
            "GIT_AUTHOR_EMAIL": "test@example.com",
            "GIT_COMMITTER_NAME": "Test Author",
            "GIT_COMMITTER_EMAIL": "test@example.com",
            "GIT_TERMINAL_PROMPT": "0",
        }
    )
    proc = subprocess.run(
        ["git", *args],
        cwd=str(repo),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _make_repo_and_task(tmp_path: Path, *, project: str = "demo-proj") -> tuple[Path, Path]:
    repo = tmp_path / "source-repo"
    repo.mkdir(parents=True)
    _git(repo, "init", "-b", "main")
    (repo / "app.py").write_text("def answer():\n    return 1\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "base")
    commit = _git(repo, "rev-parse", "HEAD")

    exp_home = tmp_path / "exp"
    task_dir = exp_home / "tasks" / "t-recall"
    task_dir.mkdir(parents=True)
    (task_dir / "task.json").write_text(
        json.dumps(
            {
                "task_id": "t-recall",
                "repository": str(repo),
                "commit": commit,
                "project": project,
                "work_done_at": "2026-11-20T12:00:00Z",
                "task_family": "fam-1",
                "strata": ["ordinary"],
                "checks": {
                    "commands": [{"name": "ok", "command": [sys.executable, "-c", "print('ok')"]}]
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (task_dir / "request.md").write_text("Make answer() return 42.\n", encoding="utf-8")
    (task_dir / "required_behavior.md").write_text("- answer() returns 42\n", encoding="utf-8")
    return exp_home, task_dir


def _make_seeded_home_with_history(
    path: Path,
    project: str,
) -> tuple[Path, str, str, str]:
    """Create a stopped home containing two active memories plus pre-trial history.

    Returns ``(home_path, mem_id_1, mem_id_2, historical_retrieval_id)``.
    The historical retrieval and citation verify that pre-trial rows copied from
    the memory set are excluded from the trial's recall and citation counts.
    """
    cfg = Config(home=path, port=free_port())
    initialize_home(cfg)

    server = MemoryServer(cfg)
    server.start()
    try:
        tools = MemoryTools(cfg, "factory-droid", harness_session_id="hist-1", project=project)
        try:
            r1 = tools.remember(
                "answer() must return 42 for demo-proj",
                "fact",
                scope=project,
                trust_level="agent",
            )
            r2 = tools.remember(
                "verify answer() returns 42 with pytest",
                "procedure",
                scope=project,
                trust_level="agent",
            )
            mem1 = str(r1["memory_id"])
            mem2 = str(r2["memory_id"])

            # Add a historical retrieval + citation placeholder so pre-trial
            # retrievals/context_links/placeholders exist in the memory set.
            hist_rec = tools.recall("answer 42")
            assert not hist_rec["degraded"]
            assert len(hist_rec["items"]) == 2
            hist_rid = str(hist_rec["retrieval_id"])
            hist_cite = tools.cite(retrieval_id=hist_rid, memory_ids=[mem1])
            assert not hist_cite["degraded"]
        finally:
            tools.close()
    finally:
        server.stop()

    return path, mem1, mem2, hist_rid


def _tool_call_msg(
    msg_id: str, ts: str, call_id: str, name: str, tool_input: dict[str, Any]
) -> dict[str, Any]:
    return {
        "type": "message",
        "id": msg_id,
        "timestamp": ts,
        "message": {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": call_id, "name": name, "input": tool_input}],
        },
    }


def _tool_result_msg(
    msg_id: str,
    ts: str,
    call_id: str,
    content: Any,
    *,
    is_error: bool = False,
) -> dict[str, Any]:
    part: dict[str, Any] = {
        "type": "tool_result",
        "tool_use_id": call_id,
        "content": content,
    }
    if is_error:
        part["is_error"] = True
    return {
        "type": "message",
        "id": msg_id,
        "timestamp": ts,
        "message": {"role": "user", "content": [part]},
    }


def _assistant_reply_msg(msg_id: str, ts: str, text: str) -> dict[str, Any]:
    return {
        "type": "message",
        "id": msg_id,
        "timestamp": ts,
        "message": {"role": "assistant", "content": text},
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


def test_memory_arm_trial_imports_transcript_and_counts_recalls_and_citations(
    tmp_path: Path,
) -> None:
    """End-to-end check of every recall outcome and citation metric against the trial home."""
    project = "demo-proj"
    exp_home, task_dir = _make_repo_and_task(tmp_path, project=project)
    source_home, mem1, mem2, hist_rid = _make_seeded_home_with_history(
        tmp_path / "source-home", project
    )

    observed_ids: dict[str, str] = {}

    def scripted_memory_trial(inv: HarnessInvocation) -> HarnessResult:
        assert inv.memory_endpoint is not None
        ep = inv.memory_endpoint
        trial_cfg = Config(home=ep.home, host=ep.host, port=ep.port)
        tools = MemoryTools(trial_cfg, ep.agent_id, project=ep.project)
        try:
            # 1. Recall that returns memories (both mem1 and mem2).
            res_hit = tools.recall("answer 42")
            assert not res_hit["degraded"]
            assert len(res_hit["items"]) == 2
            rid_hit = str(res_hit["retrieval_id"])
            observed_ids["rid_hit"] = rid_hit

            # Turn 1 citation: single citation bound to a unique reply (cites mem1).
            cite_single = tools.cite(retrieval_id=rid_hit, memory_ids=[mem1])
            assert not cite_single["degraded"]
            p_single = str(cite_single["answer_event_id"])
            observed_ids["p_single"] = p_single

            # 2. Recall that is a real miss recorded in the ledger (returned == 0).
            res_miss = tools.recall("nonexistent_xylophone_token_999")
            assert not res_miss["degraded"]
            assert len(res_miss["items"]) == 0
            rid_miss = str(res_miss["retrieval_id"])
            observed_ids["rid_miss"] = rid_miss

            # Turn 5 citations: two citations in one turn -> multi-citation reply.
            cite_multi_1 = tools.cite(retrieval_id=rid_hit, memory_ids=[mem1])
            cite_multi_2 = tools.cite(retrieval_id=rid_hit, memory_ids=[mem2])
            p_multi_1 = str(cite_multi_1["answer_event_id"])
            p_multi_2 = str(cite_multi_2["answer_event_id"])
            observed_ids["p_multi_1"] = p_multi_1
            observed_ids["p_multi_2"] = p_multi_2

            # Turn 6 citation: ambiguous turn (two assistant replies) -> unbound placeholder.
            cite_ambig = tools.cite(retrieval_id=rid_hit, memory_ids=[mem1])
            p_ambig = str(cite_ambig["answer_event_id"])
            observed_ids["p_ambig"] = p_ambig

            # Uncaptured citation: never appears in the transcript -> unbound placeholder.
            cite_orphan = tools.cite(retrieval_id=rid_hit)
            p_orphan = str(cite_orphan["answer_event_id"])
            observed_ids["p_orphan"] = p_orphan
        finally:
            tools.close()

        fake_missing_rid = str(uuid.uuid4())
        observed_ids["fake_missing_rid"] = fake_missing_rid

        transcript_rows: list[dict[str, Any]] = [
            {
                "type": "session_start",
                "id": "trial-droid-sess-1",
                "timestamp": "2026-11-26T10:00:00Z",
                "cwd": str(inv.clone_dir),
            },
            # Turn 1: hit recall + single citation + unique reply
            _tool_call_msg(
                "m1",
                "2026-11-26T10:00:01Z",
                "call-hit",
                "agent-memory___recall",
                {"query": "answer 42"},
            ),
            _tool_result_msg("m2", "2026-11-26T10:00:02Z", "call-hit", json.dumps(res_hit)),
            _tool_call_msg(
                "m3",
                "2026-11-26T10:00:03Z",
                "call-cite-1",
                "agent-memory___cite",
                {"retrieval_id": rid_hit, "memory_ids": [mem1]},
            ),
            _tool_result_msg(
                "m4",
                "2026-11-26T10:00:04Z",
                "call-cite-1",
                json.dumps({"degraded": False, "answer_event_id": p_single, "links": 2}),
            ),
            _assistant_reply_msg("reply-1", "2026-11-26T10:00:05Z", "Updated answer() to 42."),
            {"type": "agent_turn_outcome", "turnId": "turn-1", "resultKind": "text"},
            # Turn 2: miss recall (0 items, recorded in trial ledger)
            _tool_call_msg(
                "m5",
                "2026-11-26T10:00:06Z",
                "call-miss",
                "agent-memory___recall",
                {"query": "nonexistent_xylophone_token_999"},
            ),
            _tool_result_msg("m6", "2026-11-26T10:00:07Z", "call-miss", json.dumps(res_miss)),
            _assistant_reply_msg("reply-2", "2026-11-26T10:00:08Z", "No extra facts found."),
            {"type": "agent_turn_outcome", "turnId": "turn-2", "resultKind": "text"},
            # Turn 3: degraded recall (answered without the ledger)
            _tool_call_msg(
                "m7",
                "2026-11-26T10:00:09Z",
                "call-degraded",
                "agent-memory___recall",
                {"query": "style"},
            ),
            _tool_result_msg(
                "m8",
                "2026-11-26T10:00:10Z",
                "call-degraded",
                json.dumps(
                    {
                        "degraded": True,
                        "reason": "ConnectionRefusedError: server unreachable",
                        "retrieval_id": None,
                        "items": [],
                    }
                ),
            ),
            # Turn 4a: missing record with empty items & unknown retrieval_id (MUST NOT be a miss!)
            _tool_call_msg(
                "m9",
                "2026-11-26T10:00:11Z",
                "call-missing-rid",
                "agent-memory___recall",
                {"query": "ghost"},
            ),
            _tool_result_msg(
                "m10",
                "2026-11-26T10:00:12Z",
                "call-missing-rid",
                json.dumps(
                    {
                        "degraded": False,
                        "retrieval_id": fake_missing_rid,
                        "items": [],
                    }
                ),
            ),
            # Turn 4b: missing record with no tool_result at all (e.g. aborted mid-call)
            _tool_call_msg(
                "m11",
                "2026-11-26T10:00:13Z",
                "call-missing-res",
                "agent-memory___recall",
                {"query": "cut off"},
            ),
            # Turn 4c: missing record pointing to a pre-trial historical retrieval.
            _tool_call_msg(
                "m12",
                "2026-11-26T10:00:14Z",
                "call-hist-rid",
                "agent-memory___recall",
                {"query": "stale"},
            ),
            _tool_result_msg(
                "m13",
                "2026-11-26T10:00:15Z",
                "call-hist-rid",
                json.dumps({"degraded": False, "retrieval_id": hist_rid, "items": []}),
            ),
            _assistant_reply_msg("reply-3", "2026-11-26T10:00:16Z", "Continuing."),
            {"type": "agent_turn_outcome", "turnId": "turn-3", "resultKind": "text"},
            # Turn 5: two citations bound to one reply -> multi-citation reply
            _tool_call_msg(
                "m14",
                "2026-11-26T10:00:17Z",
                "call-cite-m1",
                "agent-memory___cite",
                {"retrieval_id": rid_hit, "memory_ids": [mem1]},
            ),
            _tool_result_msg(
                "m15",
                "2026-11-26T10:00:18Z",
                "call-cite-m1",
                json.dumps({"degraded": False, "answer_event_id": p_multi_1, "links": 2}),
            ),
            _tool_call_msg(
                "m16",
                "2026-11-26T10:00:19Z",
                "call-cite-m2",
                "agent-memory___cite",
                {"retrieval_id": rid_hit, "memory_ids": [mem2]},
            ),
            _tool_result_msg(
                "m17",
                "2026-11-26T10:00:20Z",
                "call-cite-m2",
                json.dumps({"degraded": False, "answer_event_id": p_multi_2, "links": 2}),
            ),
            _assistant_reply_msg("reply-multi", "2026-11-26T10:00:21Z", "Verified with pytest."),
            {"type": "agent_turn_outcome", "turnId": "turn-5", "resultKind": "text"},
            # Turn 6: ambiguous turn (two text replies) -> unbound placeholder
            _tool_call_msg(
                "m18",
                "2026-11-26T10:00:22Z",
                "call-cite-ambig",
                "agent-memory___cite",
                {"retrieval_id": rid_hit, "memory_ids": [mem1]},
            ),
            _tool_result_msg(
                "m19",
                "2026-11-26T10:00:23Z",
                "call-cite-ambig",
                json.dumps({"degraded": False, "answer_event_id": p_ambig, "links": 2}),
            ),
            _assistant_reply_msg("reply-ambig-a", "2026-11-26T10:00:24Z", "First reply."),
            _assistant_reply_msg("reply-ambig-b", "2026-11-26T10:00:25Z", "Second reply."),
            {"type": "agent_turn_outcome", "turnId": "turn-6", "resultKind": "text"},
        ]

        transcript_path = _write_jsonl(
            inv.harness_home / ".factory" / "sessions" / "clone" / "trial-droid-sess-1.jsonl",
            transcript_rows,
        )
        return HarnessResult(
            status="completed",
            last_reply="Verified with pytest.",
            transcript_path=transcript_path,
            harness_session_id="trial-droid-sess-1",
        )

    record = run_trial(
        exp_home,
        "run-mem19",
        task_dir,
        TrialConfig(
            arm="memory",
            model="local-model",
            model_base_url="http://127.0.0.1:8080/v1",
            source_home=source_home,
            trial_id="t-recall-memory",
        ),
        adapter=ScriptedHarnessAdapter(scripted_memory_trial),
    )

    assert record.status == "completed", record.failure_detail
    assert record.recall_accounting is not None
    ra = record.recall_accounting

    # Transcript import succeeded.
    assert ra.transcript_import.status == "imported"
    assert ra.transcript_import.inserted > 0
    assert ra.transcript_import.spooled == 0
    assert ra.transcript_import.failed_lines == 0

    # Recall outcome counts: 1 returned + 1 miss + 1 degraded + 3 missing_record = 6 total.
    assert ra.made_no_recall is False
    assert ra.total_recalls == 6
    assert ra.returned_count == 1
    assert ra.miss_count == 1
    assert ra.degraded_count == 1
    assert ra.missing_record_count == 3
    assert ra.total_retrieval_latency_ms is not None
    assert ra.total_retrieval_latency_ms >= 0.0

    by_outcome = {r.outcome: [x for x in ra.recalls if x.outcome == r.outcome] for r in ra.recalls}
    assert by_outcome["returned"][0].retrieval_id == observed_ids["rid_hit"]
    assert set(by_outcome["returned"][0].returned_memory_ids) == {mem1, mem2}
    assert by_outcome["miss"][0].retrieval_id == observed_ids["rid_miss"]
    assert by_outcome["miss"][0].returned_count == 0
    assert by_outcome["degraded"][0].detail == "degraded_tool_result"
    missing_details = sorted(x.detail or "" for x in by_outcome["missing_record"])
    assert missing_details == [
        "missing_tool_result",
        "retrieval_not_in_ledger",
        "retrieval_not_in_ledger",
    ]

    # Citation counts: 5 placeholders created in this trial (pre-trial history excluded!).
    ci = ra.citations
    assert ci.citations_made == 5
    assert ci.cite_calls_in_transcript == 4
    assert ci.degraded_cite_calls == 0
    assert ci.placeholder_count == 5
    assert ci.bound_placeholder_count == 3
    assert ci.unbound_placeholder_count == 2
    assert set(ci.unbound_placeholder_ids) == {observed_ids["p_ambig"], observed_ids["p_orphan"]}

    # Replies bound: reply-1 has 1 citation (single), reply-multi has 2 citations (multi).
    assert ci.bound_reply_count == 2
    assert ci.single_citation_reply_count == 1
    assert ci.multi_citation_reply_count == 1
    assert len(ci.single_citation_reply_ids) == 1
    assert len(ci.multi_citation_reply_ids) == 1

    # Returned memories declared used: both mem1 and mem2 were returned and cited.
    assert set(ci.returned_memory_ids) == {mem1, mem2}
    assert set(ci.cited_memory_ids) == {mem1, mem2}
    assert ci.returned_memories_cited_count == 2
    assert set(ci.returned_memories_cited_ids) == {mem1, mem2}

    # Persisted record.json matches the in-memory RecallAccounting verbatim.
    persisted = json.loads(record.record_path.read_text(encoding="utf-8"))
    assert persisted["recall_accounting"] == ra.to_dict()

    # Independently verify directly against the stopped trial home's DuckDB tables.
    trial_home = Path(record.paths["trial_home"] or "")
    source_con = open_direct(source_home / "memory.duckdb", read_only=True)
    try:
        baseline = capture_trial_baseline(source_con)
    finally:
        source_con.close()

    trial_con = open_direct(trial_home / "memory.duckdb", read_only=True)
    try:
        # Confirm transcript session was imported into the trial home.
        imported_sessions = trial_con.execute(
            "SELECT harness_session_id, capture_completeness FROM session_summary "
            "WHERE harness_session_id = 'trial-droid-sess-1'"
        ).fetchall()
        assert imported_sessions == [("trial-droid-sess-1", "transcript_import")]

        # Confirm exact trial retrieval count in DuckDB (excluding baseline).
        all_rids = {
            str(row[0])
            for row in trial_con.execute("SELECT retrieval_id::VARCHAR FROM retrievals").fetchall()
        }
        new_rids = all_rids - baseline.retrieval_ids
        assert new_rids == {observed_ids["rid_hit"], observed_ids["rid_miss"]}

        # Confirm exact effective_answer_bindings counts in DuckDB for this trial's placeholders.
        trial_pids = {
            observed_ids["p_single"],
            observed_ids["p_multi_1"],
            observed_ids["p_multi_2"],
            observed_ids["p_ambig"],
            observed_ids["p_orphan"],
        }
        rows = trial_con.execute(
            "SELECT placeholder_event_id::VARCHAR, answer_event_id::VARCHAR, reason_code "
            "FROM effective_answer_bindings"
        ).fetchall()
        trial_bindings = {
            str(p): (str(a) if a else None, str(rc)) for p, a, rc in rows if str(p) in trial_pids
        }
        assert trial_bindings[observed_ids["p_single"]][1] == "unique_captured_turn"
        assert (
            trial_bindings[observed_ids["p_multi_1"]][0]
            == trial_bindings[observed_ids["p_multi_2"]][0]
        )
        assert trial_bindings[observed_ids["p_ambig"]] == (None, "ambiguous_captured_turn")
        assert observed_ids["p_orphan"] not in trial_bindings
    finally:
        trial_con.close()

    # Re-running standalone account_trial_recall against the stopped trial home (both
    # with transcript_path and falling back to imported ledger events) matches every count!
    standalone_with_file = account_trial_recall(
        trial_home,
        transcript_path=Path(record.paths["transcript_path"] or ""),
        baseline=baseline,
    )
    assert standalone_with_file.total_recalls == ra.total_recalls
    assert standalone_with_file.returned_count == ra.returned_count
    assert standalone_with_file.miss_count == ra.miss_count
    assert standalone_with_file.degraded_count == ra.degraded_count
    assert standalone_with_file.missing_record_count == ra.missing_record_count
    assert standalone_with_file.citations == ra.citations

    standalone_from_ledger = account_trial_recall(trial_home, baseline=baseline)
    assert standalone_from_ledger.total_recalls == ra.total_recalls
    assert standalone_from_ledger.returned_count == ra.returned_count
    assert standalone_from_ledger.miss_count == ra.miss_count
    assert standalone_from_ledger.degraded_count == ra.degraded_count
    assert standalone_from_ledger.missing_record_count == ra.missing_record_count
    assert standalone_from_ledger.citations == ra.citations


def test_memory_arm_trial_with_no_recall_and_no_memory_arm(tmp_path: Path) -> None:
    """Memory arm with zero recalls sets made_no_recall=True; no-memory arm has None."""
    exp_home, task_dir = _make_repo_and_task(tmp_path)

    def no_recall_agent(inv: HarnessInvocation) -> HarnessResult:
        transcript = _write_jsonl(
            inv.harness_home / ".factory" / "sessions" / "clone" / "sess-no-recall.jsonl",
            [
                {
                    "type": "session_start",
                    "id": "sess-no-recall",
                    "timestamp": "2026-11-26T11:00:00Z",
                    "cwd": str(inv.clone_dir),
                },
                _tool_call_msg(
                    "m1", "2026-11-26T11:00:01Z", "call-read", "Read", {"file_path": "app.py"}
                ),
                _tool_result_msg(
                    "m2", "2026-11-26T11:00:02Z", "call-read", "def answer(): return 1"
                ),
                _assistant_reply_msg("m3", "2026-11-26T11:00:03Z", "Done without recall."),
                {"type": "agent_turn_outcome", "turnId": "t1", "resultKind": "text"},
            ],
        )
        return HarnessResult(
            status="completed",
            last_reply="Done without recall.",
            transcript_path=transcript,
            harness_session_id="sess-no-recall",
        )

    mem_record = run_trial(
        exp_home,
        "run-norecall",
        task_dir,
        TrialConfig(
            arm="memory",
            model="local-model",
            model_base_url="http://127.0.0.1:8080/v1",
            trial_id="t-mem-none",
        ),
        adapter=ScriptedHarnessAdapter(no_recall_agent),
    )
    assert mem_record.recall_accounting is not None
    assert mem_record.recall_accounting.made_no_recall is True
    assert mem_record.recall_accounting.total_recalls == 0
    assert mem_record.recall_accounting.returned_count == 0
    assert mem_record.recall_accounting.miss_count == 0
    assert mem_record.recall_accounting.degraded_count == 0
    assert mem_record.recall_accounting.missing_record_count == 0
    assert mem_record.recall_accounting.total_retrieval_latency_ms is None
    assert mem_record.recall_accounting.citations.citations_made == 0
    assert mem_record.recall_accounting.transcript_import.status == "imported"

    nomem_record = run_trial(
        exp_home,
        "run-norecall",
        task_dir,
        TrialConfig(
            arm="no_memory",
            model="local-model",
            model_base_url="http://127.0.0.1:8080/v1",
            trial_id="t-nomem",
        ),
        adapter=ScriptedHarnessAdapter(
            lambda inv: HarnessResult(status="completed", last_reply="Done.")
        ),
    )
    assert nomem_record.recall_accounting is None
    persisted = json.loads(nomem_record.record_path.read_text(encoding="utf-8"))
    assert persisted["recall_accounting"] is None


def test_custom_server_name_graph_recall_and_missing_transcript_ledger_only(
    tmp_path: Path,
) -> None:
    """Custom MCP server name binds citations; missing transcript still counts ledger retrievals."""
    exp_home, task_dir = _make_repo_and_task(tmp_path)

    # 1. Custom memory_server_name + graph recall + citation binding.
    def custom_server_agent(inv: HarnessInvocation) -> HarnessResult:
        assert inv.memory_endpoint is not None
        ep = inv.memory_endpoint
        trial_cfg = Config(home=ep.home, host=ep.host, port=ep.port)
        tools = MemoryTools(trial_cfg, ep.agent_id, project=ep.project)
        try:
            g = tools.graph("demo-proj")
            assert not g["degraded"]
            cite = tools.cite(retrieval_id=str(g["retrieval_id"]))
            assert not cite["degraded"]
            placeholder = str(cite["answer_event_id"])
        finally:
            tools.close()

        transcript = _write_jsonl(
            inv.harness_home / ".factory" / "sessions" / "clone" / "sess-custom.jsonl",
            [
                {
                    "type": "session_start",
                    "id": "sess-custom",
                    "timestamp": "2026-11-26T12:00:00Z",
                    "cwd": str(inv.clone_dir),
                },
                _tool_call_msg(
                    "g1",
                    "2026-11-26T12:00:01Z",
                    "call-graph",
                    "custom-mem___graph",
                    {"entity": "demo-proj"},
                ),
                _tool_result_msg(
                    "g2",
                    "2026-11-26T12:00:02Z",
                    "call-graph",
                    [{"type": "text", "text": json.dumps(g)}],
                ),
                _tool_call_msg(
                    "c1",
                    "2026-11-26T12:00:03Z",
                    "call-cite",
                    "custom-mem___cite",
                    {"retrieval_id": str(g["retrieval_id"])},
                ),
                _tool_result_msg(
                    "c2",
                    "2026-11-26T12:00:04Z",
                    "call-cite",
                    json.dumps({"degraded": False, "answer_event_id": placeholder, "links": 1}),
                ),
                _assistant_reply_msg("r1", "2026-11-26T12:00:05Z", "Checked the graph."),
                {"type": "agent_turn_outcome", "turnId": "t-g", "resultKind": "text"},
            ],
        )
        return HarnessResult(
            status="completed",
            last_reply="Checked the graph.",
            transcript_path=transcript,
            harness_session_id="sess-custom",
        )

    rec_custom = run_trial(
        exp_home,
        "run-custom",
        task_dir,
        TrialConfig(
            arm="memory",
            model="local-model",
            model_base_url="http://127.0.0.1:8080/v1",
            memory_server_name="custom-mem",
            trial_id="t-custom-server",
        ),
        adapter=ScriptedHarnessAdapter(custom_server_agent),
    )
    assert rec_custom.recall_accounting is not None
    ra = rec_custom.recall_accounting
    assert ra.total_recalls == 1
    assert ra.miss_count == 1
    assert ra.recalls[0].operation == "graph"
    assert ra.recalls[0].source == "transcript_and_ledger"
    assert ra.citations.bound_placeholder_count == 1
    assert ra.citations.unbound_placeholder_count == 0
    assert ra.citations.single_citation_reply_count == 1

    # 2. Missing transcript file: ledger retrieval still counted as ledger_only.
    def missing_transcript_agent(inv: HarnessInvocation) -> HarnessResult:
        assert inv.memory_endpoint is not None
        ep = inv.memory_endpoint
        trial_cfg = Config(home=ep.home, host=ep.host, port=ep.port)
        tools = MemoryTools(trial_cfg, ep.agent_id, project=ep.project)
        try:
            tools.recall("something")
        finally:
            tools.close()
        return HarnessResult(
            status="failed",
            last_reply=None,
            failure_category="timeout",
            transcript_path=inv.harness_home / "does-not-exist.jsonl",
        )

    rec_missing = run_trial(
        exp_home,
        "run-custom",
        task_dir,
        TrialConfig(
            arm="memory",
            model="local-model",
            model_base_url="http://127.0.0.1:8080/v1",
            trial_id="t-missing-transcript",
        ),
        adapter=ScriptedHarnessAdapter(missing_transcript_agent),
    )
    assert rec_missing.recall_accounting is not None
    ra_m = rec_missing.recall_accounting
    assert ra_m.transcript_import.status == "missing"
    assert ra_m.made_no_recall is False
    assert ra_m.total_recalls == 1
    assert ra_m.miss_count == 1
    assert ra_m.recalls[0].source == "ledger_only"

    # Empty baseline constant sanity check.
    assert TrialLedgerBaseline.empty().session_ids == frozenset()


def test_tool_errors_malformed_results_degraded_cite_and_corrupt_transcript(
    tmp_path: Path,
) -> None:
    """Tool errors and non-JSON recall results count as missing_record, never miss."""
    exp_home, task_dir = _make_repo_and_task(tmp_path)

    def error_edge_cases_agent(inv: HarnessInvocation) -> HarnessResult:
        transcript = _write_jsonl(
            inv.harness_home / ".factory" / "sessions" / "clone" / "sess-edges.jsonl",
            [
                {
                    "type": "session_start",
                    "id": "sess-edges",
                    "timestamp": "2026-11-26T13:00:00Z",
                    "cwd": str(inv.clone_dir),
                },
                # Recall returning an MCP error string (is_error=True) -> missing_record
                _tool_call_msg(
                    "e1",
                    "2026-11-26T13:00:01Z",
                    "call-err",
                    "agent-memory___recall",
                    {"query": "x"},
                ),
                _tool_result_msg(
                    "e2", "2026-11-26T13:00:02Z", "call-err", "MCP error: timeout", is_error=True
                ),
                # Recall returning non-JSON text without is_error -> missing_record(no_retrieval_id)
                _tool_call_msg(
                    "e3",
                    "2026-11-26T13:00:03Z",
                    "call-raw",
                    "agent-memory___recall",
                    {"query": "y"},
                ),
                _tool_result_msg("e4", "2026-11-26T13:00:04Z", "call-raw", "plain text response"),
                # Degraded cite call -> counted in cite_calls_in_transcript & degraded_cite_calls
                _tool_call_msg(
                    "e5", "2026-11-26T13:00:05Z", "call-cite-deg", "agent-memory___cite", {}
                ),
                _tool_result_msg(
                    "e6",
                    "2026-11-26T13:00:06Z",
                    "call-cite-deg",
                    json.dumps({"degraded": True, "reason": "db down", "links": 0}),
                ),
                _assistant_reply_msg("e7", "2026-11-26T13:00:07Z", "Handled errors."),
                {"type": "agent_turn_outcome", "turnId": "t-err", "resultKind": "text"},
            ],
        )
        return HarnessResult(
            status="completed",
            last_reply="Handled errors.",
            transcript_path=transcript,
            harness_session_id="sess-edges",
        )

    rec = run_trial(
        exp_home,
        "run-edges",
        task_dir,
        TrialConfig(
            arm="memory",
            model="local-model",
            model_base_url="http://127.0.0.1:8080/v1",
            trial_id="t-edges",
        ),
        adapter=ScriptedHarnessAdapter(error_edge_cases_agent),
    )
    assert rec.recall_accounting is not None
    ra = rec.recall_accounting
    assert ra.total_recalls == 2
    assert ra.miss_count == 0
    assert ra.degraded_count == 0
    assert ra.missing_record_count == 2
    assert [r.detail for r in ra.recalls] == ["tool_error", "no_retrieval_id"]
    assert ra.citations.cite_calls_in_transcript == 1
    assert ra.citations.degraded_cite_calls == 1
    assert ra.citations.citations_made == 0


def test_sources_recall_is_accounted_from_transcript_and_ledger_only(tmp_path: Path) -> None:
    """`sources` calls (memory_sources_v1) are accounted as operation='sources' in both paths."""
    exp_home, task_dir = _make_repo_and_task(tmp_path)
    seeded_home, mem1, _mem2, _hist_rid = _make_seeded_home_with_history(
        tmp_path / "seeded-sources", project="demo-proj"
    )

    def sources_agent(inv: HarnessInvocation) -> HarnessResult:
        assert inv.memory_endpoint is not None
        ep = inv.memory_endpoint
        trial_cfg = Config(home=ep.home, host=ep.host, port=ep.port)
        tools = MemoryTools(trial_cfg, ep.agent_id, project=ep.project)
        try:
            src_hit = tools.sources(mem1)
            assert not src_hit["degraded"]
            assert src_hit["found"] is True
            # Second call is not recorded in transcript so ledger_only fallback classifies it.
            src_miss = tools.sources(str(uuid.uuid4()))
            assert not src_miss["degraded"]
            assert src_miss["found"] is False
            cite = tools.cite(retrieval_id=str(src_hit["retrieval_id"]), memory_ids=[mem1])
            placeholder = str(cite["answer_event_id"])
        finally:
            tools.close()

        transcript = _write_jsonl(
            inv.harness_home / ".factory" / "sessions" / "clone" / "sess-sources.jsonl",
            [
                {
                    "type": "session_start",
                    "id": "sess-sources",
                    "timestamp": "2026-11-28T16:00:00Z",
                    "cwd": str(inv.clone_dir),
                },
                _tool_call_msg(
                    "s1",
                    "2026-11-28T16:00:01Z",
                    "call-sources",
                    "agent-memory___sources",
                    {"memory_id": mem1},
                ),
                _tool_result_msg(
                    "s2",
                    "2026-11-28T16:00:02Z",
                    "call-sources",
                    json.dumps(
                        {
                            "degraded": False,
                            "retrieval_id": src_hit["retrieval_id"],
                            "found": True,
                            "events": [],
                        }
                    ),
                ),
                _tool_call_msg(
                    "s3",
                    "2026-11-28T16:00:03Z",
                    "call-cite",
                    "agent-memory___cite",
                    {"retrieval_id": str(src_hit["retrieval_id"]), "memory_ids": [mem1]},
                ),
                _tool_result_msg(
                    "s4",
                    "2026-11-28T16:00:04Z",
                    "call-cite",
                    json.dumps({"degraded": False, "answer_event_id": placeholder, "links": 2}),
                ),
                _assistant_reply_msg("s5", "2026-11-28T16:00:05Z", "Checked memory sources."),
                {"type": "agent_turn_outcome", "turnId": "t-src", "resultKind": "text"},
            ],
        )
        return HarnessResult(
            status="completed",
            last_reply="Checked memory sources.",
            transcript_path=transcript,
            harness_session_id="sess-sources",
        )

    rec = run_trial(
        exp_home,
        "run-sources",
        task_dir,
        TrialConfig(
            arm="memory",
            model="local-model",
            model_base_url="http://127.0.0.1:8080/v1",
            source_home=seeded_home,
            trial_id="t-sources",
        ),
        adapter=ScriptedHarnessAdapter(sources_agent),
    )
    assert rec.recall_accounting is not None
    ra = rec.recall_accounting
    assert ra.total_recalls == 2
    assert ra.returned_count == 1
    assert ra.miss_count == 1
    assert [(r.operation, r.source, r.outcome, r.strategy) for r in ra.recalls] == [
        ("sources", "transcript_and_ledger", "returned", "memory_sources_v1"),
        ("sources", "ledger_only", "miss", "memory_sources_v1"),
    ]
    assert ra.citations.returned_memories_cited_ids == (mem1,)
    assert ra.citations.bound_placeholder_count == 1


def test_accounting_tracks_recall_events_and_event_context_operations(tmp_path: Path):
    from datetime import UTC, datetime, timedelta

    from agent_memory.capture.pipeline import deliver
    from agent_memory.capture.record import Record, SessionInfo

    exp_home, task_dir = _make_repo_and_task(tmp_path, project="ev-acct")
    seeded_home, _mem1, _mem2, _hist_rid = _make_seeded_home_with_history(
        tmp_path / "seeded-home", "ev-acct"
    )
    # Seed a historical two-event session in the memory set before cloning into the trial home.
    seed_cfg = Config(home=seeded_home, port=free_port())
    seed_srv = MemoryServer(seed_cfg)
    seed_srv.start()
    try:
        t0 = datetime(2026, 11, 18, 12, 0, tzinfo=UTC)
        ev_deliv = deliver(
            seed_cfg,
            [
                Record(
                    agent_id="factory-droid",
                    harness_session_id="hist-ev-sess",
                    kind="user_msg",
                    ts=t0,
                    source_key="u-hist",
                    role="user",
                    content="Which port should bluegreen listen on?",
                    session=SessionInfo(project="ev-acct", scope="global"),
                ),
                Record(
                    agent_id="factory-droid",
                    harness_session_id="hist-ev-sess",
                    kind="assistant_msg",
                    ts=t0 + timedelta(seconds=1),
                    source_key="a-hist",
                    role="assistant",
                    content="Historical deployment uses bluegreen port 4242.",
                    session=SessionInfo(project="ev-acct", scope="global"),
                ),
            ],
            deadline=10,
        )
        assert not ev_deliv.failed_paths
    finally:
        seed_srv.stop()

    def event_ops_agent(inv: HarnessInvocation) -> HarnessResult:
        assert inv.memory_endpoint is not None
        ep = inv.memory_endpoint
        tools = MemoryTools(
            Config(home=ep.home, host=ep.host, port=ep.port),
            ep.agent_id,
            project=ep.project,
        )
        try:
            ev_hit = tools.recall_events("bluegreen 4242", context_window=0)
            assert not ev_hit["degraded"]
            assert ev_hit["returned_events"] == 1
            hit_eid = str(ev_hit["sessions"][0]["best_event_id"])
            sid = str(ev_hit["sessions"][0]["session_id"])

            ev_miss = tools.recall_events("no-such-historical-marker")
            assert not ev_miss["degraded"]
            assert ev_miss["returned_events"] == 0

            nbr = tools.event_context(event_id=hit_eid, before=1, after=0)
            assert not nbr["degraded"]
            assert nbr["found"] is True

            edges = tools.event_context(session_id=sid, first=1, last=1)
            assert not edges["degraded"]
            assert edges["found"] is True

            cite_ev = tools.cite(
                retrieval_id=str(ev_hit["retrieval_id"]),
                context_event_ids=[hit_eid],
            )
            placeholder_ev = str(cite_ev["answer_event_id"])
            cite_nbr = tools.cite(
                retrieval_id=str(nbr["retrieval_id"]),
                context_event_ids=[hit_eid],
            )
            placeholder_nbr = str(cite_nbr["answer_event_id"])
        finally:
            tools.close()

        transcript = _write_jsonl(
            inv.harness_home / ".factory" / "sessions" / "clone" / "sess-ev-ops.jsonl",
            [
                {
                    "type": "session_start",
                    "id": "sess-ev-ops",
                    "timestamp": "2026-11-28T17:00:00Z",
                    "cwd": str(inv.clone_dir),
                },
                _tool_call_msg(
                    "e1",
                    "2026-11-28T17:00:01Z",
                    "call-revents",
                    "agent-memory___recall_events",
                    {"query": "bluegreen 4242"},
                ),
                _tool_result_msg(
                    "e2",
                    "2026-11-28T17:00:02Z",
                    "call-revents",
                    json.dumps(
                        {
                            "degraded": False,
                            "retrieval_id": ev_hit["retrieval_id"],
                            "returned_events": 1,
                        }
                    ),
                ),
                _tool_call_msg(
                    "e3",
                    "2026-11-28T17:00:03Z",
                    "call-cite-ev",
                    "agent-memory___cite",
                    {
                        "retrieval_id": str(ev_hit["retrieval_id"]),
                        "context_event_ids": [hit_eid],
                    },
                ),
                _tool_result_msg(
                    "e4",
                    "2026-11-28T17:00:04Z",
                    "call-cite-ev",
                    json.dumps({"degraded": False, "answer_event_id": placeholder_ev, "links": 2}),
                ),
                _assistant_reply_msg("e5", "2026-11-28T17:00:05Z", "Used recalled event 4242."),
                {"type": "agent_turn_outcome", "turnId": "t-ev-1", "resultKind": "text"},
                _tool_call_msg(
                    "c1",
                    "2026-11-28T17:00:06Z",
                    "call-ectx",
                    "agent-memory___event_context",
                    {"event_id": hit_eid, "before": 1, "after": 0},
                ),
                _tool_result_msg(
                    "c2",
                    "2026-11-28T17:00:07Z",
                    "call-ectx",
                    json.dumps(
                        {
                            "degraded": False,
                            "retrieval_id": nbr["retrieval_id"],
                            "returned_events": nbr["returned_events"],
                        }
                    ),
                ),
                _tool_call_msg(
                    "c3",
                    "2026-11-28T17:00:08Z",
                    "call-cite-nbr",
                    "agent-memory___cite",
                    {
                        "retrieval_id": str(nbr["retrieval_id"]),
                        "context_event_ids": [hit_eid],
                    },
                ),
                _tool_result_msg(
                    "c4",
                    "2026-11-28T17:00:09Z",
                    "call-cite-nbr",
                    json.dumps({"degraded": False, "answer_event_id": placeholder_nbr, "links": 2}),
                ),
                _assistant_reply_msg("c5", "2026-11-28T17:00:10Z", "Confirmed neighbor context."),
                {"type": "agent_turn_outcome", "turnId": "t-ev-ops", "resultKind": "text"},
            ],
        )
        return HarnessResult(
            status="completed",
            last_reply="Confirmed neighbor context.",
            transcript_path=transcript,
            harness_session_id="sess-ev-ops",
        )

    rec = run_trial(
        exp_home,
        "run-ev-ops",
        task_dir,
        TrialConfig(
            arm="memory",
            model="local-model",
            model_base_url="http://127.0.0.1:8080/v1",
            source_home=seeded_home,
            trial_id="t-ev-ops",
        ),
        adapter=ScriptedHarnessAdapter(event_ops_agent),
    )
    assert rec.recall_accounting is not None
    ra = rec.recall_accounting
    assert ra.total_recalls == 4
    assert ra.returned_count == 3
    assert ra.miss_count == 1
    assert {(r.operation, r.source, r.outcome, r.strategy) for r in ra.recalls} == {
        ("recall_events", "transcript_and_ledger", "returned", "event_text_v1"),
        ("recall_events", "ledger_only", "miss", "event_text_v1"),
        ("event_context", "transcript_and_ledger", "returned", "event_neighbors_v1"),
        ("event_context", "ledger_only", "returned", "session_edges_v1"),
    }
    assert ra.citations.context_event_links == 2
    assert ra.citations.bound_placeholder_count == 2
    assert len(ra.citations.returned_event_ids) >= 2
    assert ra.citations.returned_events_cited_count == 1
    assert set(ra.citations.returned_events_cited_ids) == set(ra.citations.cited_event_ids)
    assert all(len(r.returned_event_ids) >= 1 for r in ra.recalls if r.outcome == "returned")
    assert all(len(r.returned_event_ids) == 0 for r in ra.recalls if r.outcome == "miss")


def test_raw_event_rag_arm_trial_wording_event_recalls_and_citations(tmp_path: Path) -> None:
    """raw_event_rag arm serves event-only tools and accounts for event recalls & citations."""
    from datetime import UTC, datetime, timedelta

    from agent_memory.capture.pipeline import deliver
    from agent_memory.capture.record import Record, SessionInfo

    exp_home, task_dir = _make_repo_and_task(tmp_path, project="rag-proj")
    seeded_home, _mem1, _mem2, _hist_rid = _make_seeded_home_with_history(
        tmp_path / "seeded-home", "rag-proj"
    )
    seed_cfg = Config(home=seeded_home, port=free_port())
    seed_srv = MemoryServer(seed_cfg)
    seed_srv.start()
    try:
        t0 = datetime(2026, 11, 18, 14, 0, tzinfo=UTC)
        ev_deliv = deliver(
            seed_cfg,
            [
                Record(
                    agent_id="factory-droid",
                    harness_session_id="hist-rag-sess",
                    kind="user_msg",
                    ts=t0,
                    source_key="rag-u-1",
                    role="user",
                    content="Which port does bluegreen rollout use on staging?",
                    session=SessionInfo(project="rag-proj", scope="global"),
                ),
                Record(
                    agent_id="factory-droid",
                    harness_session_id="hist-rag-sess",
                    kind="assistant_msg",
                    ts=t0 + timedelta(seconds=1),
                    source_key="rag-a-1",
                    role="assistant",
                    content="Ops note: bluegreen rollout uses port 5353 on staging.",
                    session=SessionInfo(project="rag-proj", scope="global"),
                ),
            ],
            deadline=10,
        )
        assert not ev_deliv.failed_paths
    finally:
        seed_srv.stop()
    seen_enabled_tools: list[tuple[str, ...] | None] = []
    seen_wording_file: list[dict[str, Any]] = []

    def raw_rag_agent(inv: HarnessInvocation) -> HarnessResult:
        assert inv.arm == "raw_event_rag"
        assert inv.memory_endpoint is not None
        ep = inv.memory_endpoint
        seen_enabled_tools.append(ep.enabled_tools)
        assert ep.wording_path is not None
        assert ep.wording_path.is_file()
        seen_wording_file.append(json.loads(ep.wording_path.read_text(encoding="utf-8")))

        tools = MemoryTools(
            Config(home=ep.home, host=ep.host, port=ep.port),
            ep.agent_id,
            project=ep.project,
        )
        try:
            ev_hit = tools.recall_events("bluegreen 5353", context_window=0)
            eid = str(ev_hit["sessions"][0]["best_event_id"])
            nbr = tools.event_context(event_id=eid, before=1, after=1)
            cite = tools.cite(retrieval_id=str(ev_hit["retrieval_id"]), context_event_ids=[eid])
            placeholder = str(cite["answer_event_id"])
        finally:
            tools.close()

        transcript = _write_jsonl(
            inv.harness_home / ".factory" / "sessions" / "clone" / "sess-rag.jsonl",
            [
                {
                    "type": "session_start",
                    "id": "sess-rag",
                    "timestamp": "2026-11-28T19:00:00Z",
                    "cwd": str(inv.clone_dir),
                },
                _tool_call_msg(
                    "r1",
                    "2026-11-28T19:00:01Z",
                    "call-re",
                    "agent-memory___recall_events",
                    {"query": "bluegreen 5353", "context_window": 0},
                ),
                _tool_result_msg(
                    "r2",
                    "2026-11-28T19:00:02Z",
                    "call-re",
                    json.dumps(
                        {
                            "degraded": False,
                            "retrieval_id": ev_hit["retrieval_id"],
                            "returned_events": ev_hit["returned_events"],
                        }
                    ),
                ),
                _tool_call_msg(
                    "r3",
                    "2026-11-28T19:00:03Z",
                    "call-ec",
                    "agent-memory___event_context",
                    {"event_id": eid, "before": 1, "after": 1},
                ),
                _tool_result_msg(
                    "r4",
                    "2026-11-28T19:00:04Z",
                    "call-ec",
                    json.dumps(
                        {
                            "degraded": False,
                            "retrieval_id": nbr["retrieval_id"],
                            "returned_events": nbr["returned_events"],
                        }
                    ),
                ),
                _tool_call_msg(
                    "r5",
                    "2026-11-28T19:00:05Z",
                    "call-cite",
                    "agent-memory___cite",
                    {
                        "retrieval_id": str(ev_hit["retrieval_id"]),
                        "context_event_ids": [eid],
                    },
                ),
                _tool_result_msg(
                    "r6",
                    "2026-11-28T19:00:06Z",
                    "call-cite",
                    json.dumps({"degraded": False, "answer_event_id": placeholder, "links": 2}),
                ),
                _assistant_reply_msg("r7", "2026-11-28T19:00:07Z", "Staging uses port 5353."),
                {"type": "agent_turn_outcome", "turnId": "t-rag", "resultKind": "text"},
            ],
        )
        return HarnessResult(
            status="completed",
            last_reply="Staging uses port 5353.",
            transcript_path=transcript,
            harness_session_id="sess-rag",
        )

    rec = run_trial(
        exp_home,
        "run-raw-rag",
        task_dir,
        TrialConfig(
            arm="raw_event_rag",
            model="local-model",
            model_base_url="http://127.0.0.1:8080/v1",
            source_home=seeded_home,
            trial_id="t-raw-rag",
        ),
        adapter=ScriptedHarnessAdapter(raw_rag_agent),
    )
    assert seen_enabled_tools == [RAW_EVENT_RAG_TOOL_NAMES]
    assert seen_wording_file[0]["instructions"] == RAW_EVENT_RAG_INSTRUCTIONS
    assert seen_wording_file[0]["enabled_tools"] == list(RAW_EVENT_RAG_TOOL_NAMES)
    assert rec.environment["enabled_tools"] == list(RAW_EVENT_RAG_TOOL_NAMES)
    assert rec.recall_accounting is not None
    ra = rec.recall_accounting
    assert ra.total_recalls == 2
    assert ra.returned_count == 2
    assert {(r.operation, r.source, r.outcome) for r in ra.recalls} == {
        ("recall_events", "transcript_and_ledger", "returned"),
        ("event_context", "transcript_and_ledger", "returned"),
    }
    assert ra.citations.citations_made == 1
    assert ra.citations.bound_placeholder_count == 1
    assert ra.citations.returned_events_cited_count == 1
    assert ra.citations.returned_memories_cited_count == 0


def test_omp_tool_commands_recall_and_citation_accounting(tmp_path):
    """End-to-end omp 19.9.1 bash toolCommands transcript import & recall/citation accounting."""
    exp_home, task_dir = _make_repo_and_task(tmp_path, project="probe-proj")
    seeded_home, mem_id_1, _, _ = _make_seeded_home_with_history(
        tmp_path / "seeded-omp", project="probe-proj"
    )
    omp_sid = "00000000-0000-4000-8000-000000000404"

    def omp_agent(inv: HarnessInvocation) -> HarnessResult:
        ep = inv.memory_endpoint
        assert ep is not None
        assert ep.agent_id == "oh-my-pi"
        trial_cfg = Config(home=ep.home, host=ep.host, port=ep.port)
        tools = MemoryTools(trial_cfg, ep.agent_id, project=ep.project, harness_session_id="mcp-1")
        try:
            recall_res = tools.recall("answer 42")
            cite_res = tools.cite(
                retrieval_id=recall_res["retrieval_id"],
                memory_ids=[mem_id_1],
            )
        finally:
            tools.close()

        transcript = inv.harness_home / f"2027-01-01T03-01-31-047Z_{omp_sid}.jsonl"
        entries = [
            {
                "type": "session",
                "version": 3,
                "id": omp_sid,
                "timestamp": "2027-01-01T03:01:31.047Z",
                "cwd": str(inv.clone_dir),
            },
            {
                "type": "message",
                "id": "u1",
                "timestamp": "2027-01-01T03:01:31.100Z",
                "message": {
                    "role": "user",
                    "content": [{"type": "text", "text": inv.task.request}],
                },
            },
            {
                "type": "message",
                "id": "a1",
                "timestamp": "2027-01-01T03:01:32.000Z",
                "message": {
                    "role": "assistant",
                    "provider": "llama.cpp",
                    "model": "ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M",
                    "stopReason": "toolUse",
                    "content": [
                        {
                            "type": "toolCall",
                            "id": "bash_rec",
                            "name": "bash",
                            "arguments": {"command": "mcp__agent_memory_recall --help && ..."},
                        }
                    ],
                },
            },
            {
                "type": "message",
                "id": "tr1",
                "timestamp": "2027-01-01T03:01:32.300Z",
                "message": {
                    "role": "toolResult",
                    "toolCallId": "bash_rec",
                    "toolName": "bash",
                    "isError": False,
                    "content": [{"type": "text", "text": "ok"}],
                    "details": {
                        "wallTimeMs": 295.75,
                        "toolCommands": [
                            {
                                "tool": "mcp__agent_memory_recall",
                                "mode": "help",
                                "exitCode": 0,
                                "args": {},
                                "inner": {
                                    "serverName": ep.server_name,
                                    "mcpToolName": "recall",
                                    "isError": False,
                                    "rawContent": [{"type": "text", "text": "help"}],
                                },
                            },
                            {
                                "tool": "mcp__agent_memory_recall",
                                "mode": "execute",
                                "exitCode": 0,
                                "args": {"query": "answer 42"},
                                "inner": {
                                    "serverName": ep.server_name,
                                    "mcpToolName": "recall",
                                    "isError": False,
                                    "structuredContent": {
                                        "degraded": False,
                                        "retrieval_id": recall_res["retrieval_id"],
                                    },
                                },
                            },
                        ],
                    },
                },
            },
            {
                "type": "message",
                "id": "a2",
                "timestamp": "2027-01-01T03:01:33.000Z",
                "message": {
                    "role": "assistant",
                    "provider": "llama.cpp",
                    "model": "ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M",
                    "stopReason": "toolUse",
                    "content": [
                        {
                            "type": "toolCall",
                            "id": "bash_cite",
                            "name": "bash",
                            "arguments": {"command": "mcp__agent_memory_cite ..."},
                        }
                    ],
                },
            },
            {
                "type": "message",
                "id": "tr2",
                "timestamp": "2027-01-01T03:01:33.200Z",
                "message": {
                    "role": "toolResult",
                    "toolCallId": "bash_cite",
                    "toolName": "bash",
                    "isError": False,
                    "content": [{"type": "text", "text": "ok"}],
                    "details": {
                        "toolCommands": [
                            {
                                "tool": "mcp__agent_memory_cite",
                                "mode": "execute",
                                "exitCode": 0,
                                "args": {
                                    "retrieval_id": recall_res["retrieval_id"],
                                    "memory_ids": [mem_id_1],
                                },
                                "inner": {
                                    "serverName": ep.server_name,
                                    "mcpToolName": "cite",
                                    "isError": False,
                                    "structuredContent": {
                                        "degraded": False,
                                        "answer_event_id": cite_res["answer_event_id"],
                                        "links": 2,
                                        "bound_directly": False,
                                    },
                                },
                            }
                        ]
                    },
                },
            },
            {
                "type": "message",
                "id": "a3",
                "timestamp": "2027-01-01T03:01:34.000Z",
                "message": {
                    "role": "assistant",
                    "provider": "llama.cpp",
                    "model": "ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M",
                    "stopReason": "stop",
                    "content": [{"type": "text", "text": "Updated answer() to return 42."}],
                },
            },
        ]
        transcript.write_text("\n".join(json.dumps(e) for e in entries) + "\n", encoding="utf-8")
        return HarnessResult(
            status="completed",
            last_reply="Updated answer() to return 42.",
            transcript_path=transcript,
            harness_session_id=omp_sid,
            transcript_harness="omp",
        )

    class _OmpScriptedAdapter(ScriptedHarnessAdapter):
        memory_agent_id = "oh-my-pi"

    adapter = _OmpScriptedAdapter(omp_agent)
    rec = run_trial(
        exp_home,
        "run-omp-acct",
        task_dir,
        TrialConfig(
            arm="memory",
            model="llama.cpp/ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M",
            model_base_url="http://127.0.0.1:9931",
            source_home=seeded_home,
            trial_id="t-omp-acct",
        ),
        adapter=adapter,
    )
    assert rec.recall_accounting is not None
    ra = rec.recall_accounting
    assert ra.transcript_import.status == "imported"
    assert ra.transcript_import.harness == "omp"
    assert ra.total_recalls == 1
    assert ra.recalls[0].source == "transcript_and_ledger"
    assert ra.recalls[0].call_id == "bash_rec#cmd:1"
    assert ra.citations.cite_calls_in_transcript == 1
    assert ra.citations.placeholder_count == 1
    assert ra.citations.bound_placeholder_count == 1
    assert ra.citations.unbound_placeholder_count == 0
    assert ra.citations.returned_memories_cited_count == 1

    # Also verify ledger-only fallback (no transcript path/records) preserves tool_commands!
    trial_home = Path(rec.paths["trial_home"] or "")
    seed_con = open_direct(seeded_home / "memory.duckdb", read_only=True)
    try:
        baseline = capture_trial_baseline(seed_con)
    finally:
        seed_con.close()
    recomputed = account_trial_recall(
        trial_home,
        harness="omp",
        baseline=baseline,
    )
    assert recomputed.total_recalls == 1
    assert recomputed.recalls[0].source == "transcript_and_ledger"
    assert recomputed.citations.cite_calls_in_transcript == 1
    assert recomputed.citations.bound_placeholder_count == 1
    assert recomputed.citations.unbound_placeholder_count == 0


def test_omp_single_underscore_and_multi_command_bash_accounting(tmp_path):
    """Verify multi-command bash toolCommands and direct single-underscore mcp__ calls."""
    from agent_memory.usefulness import is_memory_tool_call

    assert is_memory_tool_call({"tool_name": "mcp__agent_memory_recall"}, "recall")
    assert is_memory_tool_call({"tool_name": "mcp__agent_memory_cite"}, "cite")
    assert is_memory_tool_call(
        {"tool_name": "mcp__custom_srv_recall"}, "recall", server_name="custom-srv"
    )
    assert is_memory_tool_call(
        {"mcp_server": "agent-memory", "mcp_tool_name": "recall", "tool_name": "other"},
        "recall",
    )

    home = tmp_path / "acct-multi"
    cfg = Config(home=home, port=free_port())
    initialize_home(cfg)
    srv = MemoryServer(cfg)
    srv.start()

    stopped = False
    try:
        tools = MemoryTools(cfg, "oh-my-pi", project="p1", harness_session_id="s-multi")
        try:
            r1 = tools.recall("first")
            r2 = tools.recall("second")
            c1 = tools.cite(retrieval_id=r1["retrieval_id"])
        finally:
            tools.close()

        from agent_memory.adapters.omp_transcript import OmpAdapter

        sid = "00000000-0000-4000-8000-000000000505"
        transcript = tmp_path / f"{sid}.jsonl"
        entries = [
            {"type": "session", "version": 3, "id": sid, "timestamp": "2027-01-01T05:00:00Z"},
            {
                "type": "message",
                "id": "u1",
                "timestamp": "2027-01-01T05:00:01Z",
                "message": {"role": "user", "content": [{"type": "text", "text": "go"}]},
            },
            {
                "type": "message",
                "id": "a1",
                "timestamp": "2027-01-01T05:00:02Z",
                "message": {
                    "role": "assistant",
                    "stopReason": "toolUse",
                    "content": [
                        {
                            "type": "toolCall",
                            "id": "bash_all",
                            "name": "bash",
                            "arguments": {"command": "recall1 && recall2 && cite1"},
                        }
                    ],
                },
            },
            {
                "type": "message",
                "id": "tr1",
                "timestamp": "2027-01-01T05:00:03Z",
                "message": {
                    "role": "toolResult",
                    "toolCallId": "bash_all",
                    "toolName": "bash",
                    "isError": False,
                    "content": [{"type": "text", "text": "ok"}],
                    "details": {
                        "toolCommands": [
                            {
                                "tool": "mcp__agent_memory_recall",
                                "mode": "execute",
                                "exitCode": 0,
                                "inner": {
                                    "serverName": "agent-memory",
                                    "mcpToolName": "recall",
                                    "isError": False,
                                    "structuredContent": {"retrieval_id": r1["retrieval_id"]},
                                },
                            },
                            {
                                "tool": "mcp__agent_memory_recall",
                                "mode": "execute",
                                "exitCode": 0,
                                "inner": {
                                    "serverName": "agent-memory",
                                    "mcpToolName": "recall",
                                    "isError": False,
                                    "structuredContent": {"retrieval_id": r2["retrieval_id"]},
                                },
                            },
                            {
                                "tool": "mcp__agent_memory_cite",
                                "mode": "execute",
                                "exitCode": 0,
                                "inner": {
                                    "serverName": "agent-memory",
                                    "mcpToolName": "cite",
                                    "isError": False,
                                    "structuredContent": {"answer_event_id": c1["answer_event_id"]},
                                },
                            },
                        ]
                    },
                },
            },
            {
                "type": "message",
                "id": "a2",
                "timestamp": "2027-01-01T05:00:04Z",
                "message": {
                    "role": "assistant",
                    "stopReason": "stop",
                    "content": [{"type": "text", "text": "Done."}],
                },
            },
        ]
        transcript.write_text("\n".join(json.dumps(e) for e in entries) + "\n", encoding="utf-8")
        records = OmpAdapter().from_transcript(transcript)
        srv.stop()
        stopped = True
        ra = account_trial_recall(
            home,
            transcript_records=records,
            harness="omp",
            baseline=TrialLedgerBaseline.empty(),
        )
        assert ra.total_recalls == 2
        assert {r.retrieval_id for r in ra.recalls} == {r1["retrieval_id"], r2["retrieval_id"]}
        assert all(r.source == "transcript_and_ledger" for r in ra.recalls)
        assert [r.call_id for r in ra.recalls] == ["bash_all#cmd:0", "bash_all#cmd:1"]
        assert ra.citations.cite_calls_in_transcript == 1
    finally:
        if not stopped:
            srv.stop()


def test_omp_pre_dispatch_arg_errors_do_not_inflate_missing_record(tmp_path):
    """Exclude pre-dispatch omp CLI arg errors while keeping conservative missing_record."""
    from datetime import UTC, datetime

    from agent_memory.adapters.omp_transcript import OmpAdapter
    from agent_memory.capture.record import Record

    home = tmp_path / "acct-predispatch"
    cfg = Config(home=home, port=free_port())
    initialize_home(cfg)
    srv = MemoryServer(cfg)
    srv.start()
    stopped = False
    try:
        tools = MemoryTools(cfg, "oh-my-pi", project="p1", harness_session_id="s-pre")
        try:
            real_recall = tools.recall("valid query")
        finally:
            tools.close()
        srv.stop()
        stopped = True

        # 1. Exact live omp 19.9.1 shape: exitCode=2, args={}, no inner key.
        sid_pre = "00000000-0000-4000-8000-000000000601"
        transcript_pre = tmp_path / f"{sid_pre}.jsonl"
        entries_pre = [
            {"type": "session", "version": 3, "id": sid_pre, "timestamp": "2027-01-01T06:00:00Z"},
            {
                "type": "message",
                "id": "u1",
                "timestamp": "2027-01-01T06:00:01Z",
                "message": {"role": "user", "content": [{"type": "text", "text": "go"}]},
            },
            {
                "type": "message",
                "id": "a1",
                "timestamp": "2027-01-01T06:00:02Z",
                "message": {
                    "role": "assistant",
                    "stopReason": "toolUse",
                    "content": [
                        {
                            "type": "toolCall",
                            "id": "bash_pre",
                            "name": "bash",
                            "arguments": {"command": "mcp__agent_memory_recall"},
                        }
                    ],
                },
            },
            {
                "type": "message",
                "id": "tr1",
                "timestamp": "2027-01-01T06:00:03Z",
                "message": {
                    "role": "toolResult",
                    "toolCallId": "bash_pre",
                    "toolName": "bash",
                    "isError": True,
                    "content": [{"type": "text", "text": "missing query"}],
                    "details": {
                        "toolCommands": [
                            {
                                "tool": "mcp__agent_memory_recall",
                                "mode": "execute",
                                "exitCode": 2,
                                "args": {},
                            },
                            {
                                "tool": "mcp__agent_memory_cite",
                                "mode": "execute",
                                "exitCode": 2,
                                "args": {},
                            },
                        ]
                    },
                },
            },
        ]
        transcript_pre.write_text(
            "\n".join(json.dumps(e) for e in entries_pre) + "\n", encoding="utf-8"
        )
        # Exclude the real recall via baseline so only transcript-derived entries are counted.
        con = open_direct(home / "memory.duckdb", read_only=True)
        try:
            baseline_with_real = capture_trial_baseline(con)
        finally:
            con.close()

        ra_pre = account_trial_recall(
            home,
            transcript_records=OmpAdapter().from_transcript(transcript_pre),
            harness="omp",
            baseline=baseline_with_real,
        )
        assert ra_pre.made_no_recall is True
        assert ra_pre.total_recalls == 0
        assert ra_pre.missing_record_count == 0
        assert ra_pre.citations.cite_calls_in_transcript == 0
        assert ra_pre.citations.degraded_cite_calls == 0

        # 2. Dispatched call with inner present and no ledger row STILL counts as missing_record.
        sid_disp = "00000000-0000-4000-8000-000000000602"
        transcript_disp = tmp_path / f"{sid_disp}.jsonl"
        entries_disp = [
            {"type": "session", "version": 3, "id": sid_disp, "timestamp": "2027-01-01T06:01:00Z"},
            {
                "type": "message",
                "id": "u1",
                "timestamp": "2027-01-01T06:01:01Z",
                "message": {"role": "user", "content": [{"type": "text", "text": "go"}]},
            },
            {
                "type": "message",
                "id": "a1",
                "timestamp": "2027-01-01T06:01:02Z",
                "message": {
                    "role": "assistant",
                    "stopReason": "toolUse",
                    "content": [
                        {
                            "type": "toolCall",
                            "id": "bash_err",
                            "name": "bash",
                            "arguments": {"command": "mcp__agent_memory_recall ..."},
                        }
                    ],
                },
            },
            {
                "type": "message",
                "id": "tr1",
                "timestamp": "2027-01-01T06:01:03Z",
                "message": {
                    "role": "toolResult",
                    "toolCallId": "bash_err",
                    "toolName": "bash",
                    "isError": True,
                    "content": [{"type": "text", "text": "server error"}],
                    "details": {
                        "toolCommands": [
                            {
                                "tool": "mcp__agent_memory_recall",
                                "mode": "execute",
                                "exitCode": 1,
                                "args": {"query": "boom"},
                                "inner": {
                                    "serverName": "agent-memory",
                                    "mcpToolName": "recall",
                                    "isError": True,
                                },
                            }
                        ]
                    },
                },
            },
        ]
        transcript_disp.write_text(
            "\n".join(json.dumps(e) for e in entries_disp) + "\n", encoding="utf-8"
        )
        ra_disp = account_trial_recall(
            home,
            transcript_records=OmpAdapter().from_transcript(transcript_disp),
            harness="omp",
            baseline=baseline_with_real,
        )
        assert ra_disp.total_recalls == 1
        assert ra_disp.missing_record_count == 1
        assert ra_disp.recalls[0].source == "transcript_only"
        assert ra_disp.recalls[0].outcome == "missing_record"
        assert ra_disp.recalls[0].detail == "tool_error"
        assert ra_disp.recalls[0].call_id == "bash_err#cmd:0"

        # 3. Legacy stored tool_commands omitting has_inner keeps conservative missing_record.
        ts = datetime(2027, 1, 1, 6, 2, tzinfo=UTC)
        legacy_records = [
            Record(
                agent_id="oh-my-pi",
                harness_session_id="s-legacy",
                kind="tool_call",
                source_key="bash_legacy",
                role="assistant",
                ts=ts,
                seq=1,
                payload={"tool_name": "bash"},
            ),
            Record(
                agent_id="oh-my-pi",
                harness_session_id="s-legacy",
                kind="tool_result",
                source_key="res_legacy",
                parent_key="bash_legacy",
                parent_kind="tool_call",
                role="tool",
                ts=ts,
                seq=2,
                payload={
                    "tool_name": "bash",
                    "is_error": True,
                    "tool_commands": [
                        {
                            "tool": "mcp__agent_memory_recall",
                            "mode": "execute",
                            "exit_code": 2,
                            "args": {},
                        }
                    ],
                },
            ),
        ]
        ra_legacy = account_trial_recall(
            home,
            transcript_records=legacy_records,
            harness="omp",
            baseline=baseline_with_real,
        )
        assert ra_legacy.total_recalls == 1
        assert ra_legacy.missing_record_count == 1
        assert ra_legacy.recalls[0].source == "transcript_only"
        assert ra_legacy.recalls[0].detail == "tool_error"
        assert ra_legacy.recalls[0].call_id == "bash_legacy#cmd:0"

        # 4. Mixed bash call: pre-dispatch error + real ledger recall keeps call_id aligned.
        sid_mix = "00000000-0000-4000-8000-000000000603"
        transcript_mix = tmp_path / f"{sid_mix}.jsonl"
        entries_mix = [
            {"type": "session", "version": 3, "id": sid_mix, "timestamp": "2027-01-01T06:03:00Z"},
            {
                "type": "message",
                "id": "u1",
                "timestamp": "2027-01-01T06:03:01Z",
                "message": {"role": "user", "content": [{"type": "text", "text": "go"}]},
            },
            {
                "type": "message",
                "id": "a1",
                "timestamp": "2027-01-01T06:03:02Z",
                "message": {
                    "role": "assistant",
                    "stopReason": "toolUse",
                    "content": [
                        {
                            "type": "toolCall",
                            "id": "bash_mix",
                            "name": "bash",
                            "arguments": {"command": "recall; recall valid"},
                        }
                    ],
                },
            },
            {
                "type": "message",
                "id": "tr1",
                "timestamp": "2027-01-01T06:03:03Z",
                "message": {
                    "role": "toolResult",
                    "toolCallId": "bash_mix",
                    "toolName": "bash",
                    "isError": False,
                    "content": [{"type": "text", "text": "ok"}],
                    "details": {
                        "toolCommands": [
                            {
                                "tool": "mcp__agent_memory_recall",
                                "mode": "execute",
                                "exitCode": 2,
                                "args": {},
                            },
                            {
                                "tool": "mcp__agent_memory_recall",
                                "mode": "execute",
                                "exitCode": 0,
                                "args": {"query": "valid query"},
                                "inner": {
                                    "serverName": "agent-memory",
                                    "mcpToolName": "recall",
                                    "isError": False,
                                    "structuredContent": {
                                        "degraded": False,
                                        "retrieval_id": real_recall["retrieval_id"],
                                    },
                                },
                            },
                        ]
                    },
                },
            },
        ]
        transcript_mix.write_text(
            "\n".join(json.dumps(e) for e in entries_mix) + "\n", encoding="utf-8"
        )
        ra_mix = account_trial_recall(
            home,
            transcript_records=OmpAdapter().from_transcript(transcript_mix),
            harness="omp",
            baseline=TrialLedgerBaseline.empty(),
        )
        assert ra_mix.total_recalls == 1
        assert ra_mix.missing_record_count == 0
        assert ra_mix.recalls[0].source == "transcript_and_ledger"
        assert ra_mix.recalls[0].retrieval_id == real_recall["retrieval_id"]
        assert ra_mix.recalls[0].call_id == "bash_mix#cmd:1"
    finally:
        if not stopped:
            srv.stop()


def test_accounting_nested_envelopes_blobs_degraded_omp_cite_and_direct_citations(
    tmp_path: Path,
) -> None:
    """Accounting unwraps nested envelopes, reads blob results, and classifies direct citations."""
    from datetime import UTC, datetime

    from agent_memory.adapters.omp_transcript import OmpAdapter
    from agent_memory.capture.blobs import BLOB_THRESHOLD
    from agent_memory.capture.pipeline import deliver
    from agent_memory.capture.record import Record, SessionInfo
    from agent_memory.db import MemoryClient

    exp_home, task_dir = _make_repo_and_task(tmp_path, project="edge-acct")
    seeded_home, mem_id, _mem2, _hist_rid = _make_seeded_home_with_history(
        tmp_path / "seeded-edge", project="edge-acct"
    )

    direct_ids: dict[str, str] = {}

    def edge_agent(inv: HarnessInvocation) -> HarnessResult:
        assert inv.memory_endpoint is not None
        ep = inv.memory_endpoint
        trial_cfg = Config(home=ep.home, host=ep.host, port=ep.port)

        # Deliver one real assistant_msg and one user_msg so cite() can target them directly.
        t0 = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)
        deliv = deliver(
            trial_cfg,
            [
                Record(
                    agent_id=ep.agent_id,
                    harness_session_id="sess-edge-acct",
                    kind="user_msg",
                    ts=t0,
                    source_key="edge-user-1",
                    role="user",
                    content="Check the answer value.",
                    session=SessionInfo(project=ep.project, scope="global"),
                ),
                Record(
                    agent_id=ep.agent_id,
                    harness_session_id="sess-edge-acct",
                    kind="assistant_msg",
                    ts=t0,
                    source_key="edge-asst-1",
                    role="assistant",
                    content="The answer is 42.",
                    session=SessionInfo(project=ep.project, scope="global"),
                ),
            ],
            deadline=10,
        )
        assert not deliv.failed_paths
        assert deliv.written is not None
        assert deliv.written.events == 2

        tools = MemoryTools(trial_cfg, ep.agent_id, project=ep.project)
        try:
            r_nested = tools.recall("answer 42")
            r_blob = tools.recall("answer 42")
            # Query the exact delivered event IDs from the live server.
            with MemoryClient.from_config(trial_cfg) as client:
                cols, rows = client.query(
                    "SELECT event_id::VARCHAR AS event_id, kind, content FROM events "
                    "WHERE content IN ('The answer is 42.', 'Check the answer value.')"
                )
            ev_rows = [dict(zip(cols, row, strict=True)) for row in rows]
            asst_eid = next(row["event_id"] for row in ev_rows if row["kind"] == "assistant_msg")
            user_eid = next(row["event_id"] for row in ev_rows if row["kind"] == "user_msg")
            direct_ids["asst"] = str(asst_eid)
            direct_ids["user"] = str(user_eid)

            # Direct citation to an actual assistant reply -> direct_answer_id.
            tools.cite(
                retrieval_id=str(r_nested["retrieval_id"]),
                memory_ids=[mem_id],
                answer_event_id=direct_ids["asst"],
            )
            # Direct citation to a non-reply (user_msg) -> invalid_answer_target.
            tools.cite(
                retrieval_id=str(r_blob["retrieval_id"]),
                memory_ids=[mem_id],
                answer_event_id=direct_ids["user"],
            )
        finally:
            tools.close()

        nested_envelope = json.dumps(
            [
                {"type": "text", "text": "not-json-preamble"},
                {
                    "structuredContent": {
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps(
                                    {
                                        "degraded": False,
                                        "retrieval_id": r_nested["retrieval_id"],
                                    }
                                ),
                            }
                        ]
                    }
                },
            ]
        )
        # Oversized payload (> BLOB_THRESHOLD) with padding first puts retrieval_id past
        # INLINE_BYTES so ledger-only accounting must read the blob file to recover it.
        blob_envelope = json.dumps(
            {
                "padding": "P" * (BLOB_THRESHOLD + 2048),
                "degraded": False,
                "retrieval_id": r_blob["retrieval_id"],
            }
        )
        transcript = _write_jsonl(
            inv.harness_home / ".factory" / "sessions" / "clone" / "sess-edge-acct.jsonl",
            [
                {
                    "type": "session_start",
                    "id": "sess-edge-acct",
                    "timestamp": "2026-11-29T12:00:00Z",
                    "cwd": str(inv.clone_dir),
                },
                _tool_call_msg(
                    "n1",
                    "2026-11-29T12:00:01Z",
                    "call-nested",
                    "agent-memory___recall",
                    {"query": "answer 42"},
                ),
                _tool_result_msg("n2", "2026-11-29T12:00:02Z", "call-nested", nested_envelope),
                _tool_call_msg(
                    "n3",
                    "2026-11-29T12:00:03Z",
                    "call-blob",
                    "agent-memory___recall",
                    {"query": "answer 42"},
                ),
                _tool_result_msg("n4", "2026-11-29T12:00:04Z", "call-blob", blob_envelope),
                _assistant_reply_msg("n5", "2026-11-29T12:00:05Z", "Done with edge cases."),
                {"type": "agent_turn_outcome", "turnId": "t-edge", "resultKind": "text"},
            ],
        )
        return HarnessResult(
            status="completed",
            last_reply="Done with edge cases.",
            transcript_path=transcript,
            harness_session_id="sess-edge-acct",
        )

    rec = run_trial(
        exp_home,
        "run-edge-acct",
        task_dir,
        TrialConfig(
            arm="memory",
            model="local-model",
            model_base_url="http://127.0.0.1:8080/v1",
            source_home=seeded_home,
            trial_id="t-edge-acct",
        ),
        adapter=ScriptedHarnessAdapter(edge_agent),
    )
    assert rec.status == "completed", rec.failure_detail
    assert rec.recall_accounting is not None
    ra = rec.recall_accounting
    assert ra.total_recalls == 2
    assert ra.missing_record_count == 0
    assert [r.source for r in ra.recalls] == ["transcript_and_ledger", "transcript_and_ledger"]

    by_orig = {c.original_answer_event_id: c for c in ra.citations.citations}
    assert by_orig[direct_ids["asst"]].binding_reason == "direct_answer_id"
    assert by_orig[direct_ids["asst"]].bound_answer_event_id == direct_ids["asst"]
    assert by_orig[direct_ids["user"]].binding_reason == "invalid_answer_target"
    assert by_orig[direct_ids["user"]].bound_answer_event_id is None

    # Recompute directly from the trial ledger (without transcript_records) so _ledger_tool_pairs
    # reads the truncated blob from trial-home/blobs/ to recover call-blob's retrieval_id.
    trial_home = Path(rec.paths["trial_home"] or "")
    trial_con = open_direct(trial_home / "memory.duckdb", read_only=True)
    try:
        trunc_rows = trial_con.execute(
            "SELECT count(*) FROM events WHERE kind = 'tool_result' "
            "AND truncated = TRUE AND blob_ref IS NOT NULL"
        ).fetchone()
        assert trunc_rows is not None
        assert trunc_rows[0] >= 1
    finally:
        trial_con.close()

    seed_con = open_direct(seeded_home / "memory.duckdb", read_only=True)
    try:
        baseline = capture_trial_baseline(seed_con)
    finally:
        seed_con.close()
    recomputed = account_trial_recall(trial_home, harness="droid", baseline=baseline)
    assert recomputed.total_recalls == 2
    assert recomputed.missing_record_count == 0
    assert [r.source for r in recomputed.recalls] == [
        "transcript_and_ledger",
        "transcript_and_ledger",
    ]

    # Also verify degraded cite call inside omp bash toolCommands increments degraded_cite_calls.
    omp_sid = "00000000-0000-4000-8000-000000000909"
    omp_transcript = tmp_path / f"{omp_sid}.jsonl"
    omp_transcript.write_text(
        "\n".join(
            json.dumps(e)
            for e in [
                {
                    "type": "session",
                    "version": 3,
                    "id": omp_sid,
                    "timestamp": "2027-01-01T04:00:00Z",
                    "cwd": str(tmp_path),
                },
                {
                    "type": "message",
                    "id": "oa1",
                    "timestamp": "2027-01-01T04:00:01Z",
                    "message": {
                        "role": "assistant",
                        "stopReason": "toolUse",
                        "content": [
                            {
                                "type": "toolCall",
                                "id": "bash_deg_cite",
                                "name": "bash",
                                "arguments": {"command": "mcp__agent_memory_cite"},
                            }
                        ],
                    },
                },
                {
                    "type": "message",
                    "id": "otr1",
                    "timestamp": "2027-01-01T04:00:02Z",
                    "message": {
                        "role": "toolResult",
                        "toolCallId": "bash_deg_cite",
                        "toolName": "bash",
                        "isError": False,
                        "content": [{"type": "text", "text": "degraded"}],
                        "details": {
                            "toolCommands": [
                                {
                                    "tool": "mcp__agent_memory_cite",
                                    "mode": "execute",
                                    "exitCode": 0,
                                    "args": {},
                                    "inner": {
                                        "serverName": "agent-memory",
                                        "mcpToolName": "cite",
                                        "isError": False,
                                        "structuredContent": {
                                            "degraded": True,
                                            "reason": "db unavailable",
                                            "links": 0,
                                        },
                                    },
                                }
                            ]
                        },
                    },
                },
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    omp_acct = account_trial_recall(
        seeded_home,
        transcript_records=OmpAdapter().from_transcript(omp_transcript),
        harness="omp",
        baseline=baseline,
    )
    assert omp_acct.citations.cite_calls_in_transcript == 1
    assert omp_acct.citations.degraded_cite_calls == 1
