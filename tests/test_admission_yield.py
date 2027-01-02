"""Tests for MEM-44: read-only projection clipping loss and admission yield audit."""

from __future__ import annotations

import hashlib
import io
import json
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import duckdb
import pytest
from rich.console import Console

from agent_memory import endpoints
from agent_memory.admission import run
from agent_memory.admission.examples import example_for
from agent_memory.admission.fit import fit_approver
from agent_memory.admission.review import ReviewController
from agent_memory.admission.store import AdmissionStore, write_jsonl
from agent_memory.admission.yield_audit import (
    YIELD_AUDIT_VERSION,
    classify_missing_value_kind,
    classify_retirement_reason,
    render_yield_audit,
    yield_audit,
)
from agent_memory.capture import blobs
from agent_memory.capture.pipeline import make_redactor
from agent_memory.capture.record import Record, SessionInfo
from agent_memory.capture.writer import Writer
from agent_memory.cli import main
from agent_memory.config import Config
from agent_memory.db import MemoryClient, MemoryServer, open_direct
from agent_memory.judge.drafter import Draft
from agent_memory.judge.label_controller import Action
from agent_memory.judge.lesson import Claim, Lesson
from agent_memory.judge.projection import (
    ASSISTANT_CHARS,
    ERROR_RESULT_CHARS,
    MAX_CHARS,
    MAX_TOOL_CALLS,
    NEXT_USER_CHARS,
    OK_RESULT_CHARS,
    TOOL_INPUT_CHARS,
    USER_CHARS,
    FullEvent,
    build_projection,
    diagnose_projection,
    diagnose_projection_text,
)
from agent_memory.judge.questions import DEFAULT_THRESHOLDS
from agent_memory.judge.store import RunStore
from agent_memory.judge.triggers import Candidate
from agent_memory.lifecycle import HUMAN_AGENT, LifecyclePlan, stable_id
from tests.support import insert_rows, seed_migrations_through


def _candidate(
    event_ids: list[str],
    *,
    item_id: str = "item-1",
    next_user_event_id: str | None = None,
    outcome_reason: str | None = "completed",
    project: str = "demo",
    tool_error_count: int = 0,
) -> Candidate:
    return Candidate(
        item_id=item_id,
        session_id="sess-1",
        project=project,
        session_started_at="2026-11-10T00:00:00+00:00",
        turn_event_id=event_ids[0],
        event_ids=event_ids,
        next_user_event_id=next_user_event_id,
        outcome_reason=outcome_reason,
        flags=["T0"],
        stratum="T0",
        facts={"tool_error_count": tool_error_count},
        next_provenance="human" if next_user_event_id else None,
    )


def test_projection_clipping_every_bound_exact_boundaries_and_unchanged_output():
    # 1. Exact boundary (len == limit) is NOT clipped; len == limit + 1 IS clipped.
    unclipped_events = [
        FullEvent("u1", "user_msg", "u" * USER_CHARS, None, None),
        FullEvent(
            "tc1",
            "tool_call",
            "x" * TOOL_INPUT_CHARS,
            {"tool_name": "Execute"},
            None,
        ),
        FullEvent("tr1", "tool_result", "o" * OK_RESULT_CHARS, {"is_error": False}, "tc1"),
        FullEvent("tc2", "tool_call", "cmd", {"tool_name": "Execute"}, None),
        FullEvent("tr2", "tool_result", "e" * ERROR_RESULT_CHARS, {"is_error": True}, "tc2"),
        FullEvent("a1", "assistant_msg", "a" * ASSISTANT_CHARS, None, None),
    ]
    next_ok = FullEvent("nu1", "user_msg", "n" * NEXT_USER_CHARS, None, None)
    cand_ok = _candidate(
        ["u1", "tc1", "tr1", "tc2", "tr2", "a1"],
        next_user_event_id="nu1",
        tool_error_count=1,
    )
    proj_ok = build_projection(cand_ok, unclipped_events, next_ok)
    clip_ok = diagnose_projection(cand_ok, unclipped_events, next_ok)
    assert clip_ok.any_clipped is False
    assert clip_ok.drafter_clipped is False
    assert all(not v for v in clip_ok.bound_flags().values())
    assert clip_ok.tool_calls_total == 2
    assert clip_ok.tool_calls_omitted == 0
    assert "…" not in proj_ok.text
    assert "omitted" not in proj_ok.text
    assert "[projection cut]" not in proj_ok.text
    assert diagnose_projection_text(proj_ok.text).any_clipped is False

    # 2. User chars clipped (after stripping harness block).
    user_over = FullEvent(
        "u1",
        "user_msg",
        "<system-reminder>ignore</system-reminder>" + ("u" * (USER_CHARS + 1)),
        None,
        None,
    )
    clip_user = diagnose_projection(_candidate(["u1"]), [user_over], None)
    proj_user = build_projection(_candidate(["u1"]), [user_over], None)
    assert clip_user.user_chars is True
    assert clip_user.any_clipped is True
    assert clip_user.drafter_clipped is True
    assert "… [1 harness block(s) removed]" in proj_user.text
    assert diagnose_projection_text(proj_user.text).user_chars is True

    # 3. Assistant chars clipped.
    asst_over = FullEvent("a1", "assistant_msg", "a" * (ASSISTANT_CHARS + 1), None, None)
    clip_asst = diagnose_projection(_candidate(["a1"]), [asst_over], None)
    proj_asst = build_projection(_candidate(["a1"]), [asst_over], None)
    assert clip_asst.assistant_chars is True
    assert clip_asst.user_chars is False
    assert diagnose_projection_text(proj_asst.text).assistant_chars is True

    # 4. Tool input chars clipped.
    tc_over = FullEvent(
        "tc1",
        "tool_call",
        "",
        {"tool_name": "Execute", "tool_input": {"command": "x" * (TOOL_INPUT_CHARS + 10)}},
        None,
    )
    clip_tc = diagnose_projection(_candidate(["tc1"]), [tc_over], None)
    proj_tc = build_projection(_candidate(["tc1"]), [tc_over], None)
    assert clip_tc.tool_input_chars is True
    assert clip_tc.tool_inputs_clipped == 1
    assert diagnose_projection_text(proj_tc.text).tool_input_chars is True

    # 5. OK result chars clipped.
    ok_events = [
        FullEvent("tc1", "tool_call", "run", {"tool_name": "Execute"}, None),
        FullEvent("tr1", "tool_result", "o" * (OK_RESULT_CHARS + 1), {"is_error": False}, "tc1"),
    ]
    clip_ok_res = diagnose_projection(_candidate(["tc1", "tr1"]), ok_events, None)
    proj_ok_res = build_projection(_candidate(["tc1", "tr1"]), ok_events, None)
    assert clip_ok_res.ok_result_chars is True
    assert clip_ok_res.ok_results_clipped == 1
    assert clip_ok_res.err_result_chars is False
    assert diagnose_projection_text(proj_ok_res.text).ok_result_chars is True

    # 6. Error result chars clipped.
    err_events = [
        FullEvent("tc1", "tool_call", "run", {"tool_name": "Execute"}, None),
        FullEvent("tr1", "tool_result", "e" * (ERROR_RESULT_CHARS + 1), {"is_error": True}, "tc1"),
    ]
    clip_err_res = diagnose_projection(
        _candidate(["tc1", "tr1"], tool_error_count=1), err_events, None
    )
    proj_err_res = build_projection(
        _candidate(["tc1", "tr1"], tool_error_count=1), err_events, None
    )
    assert clip_err_res.err_result_chars is True
    assert clip_err_res.err_results_clipped == 1
    assert clip_err_res.ok_result_chars is False
    assert diagnose_projection_text(proj_err_res.text).err_result_chars is True

    # 7. Max tool calls (12 -> not clipped; 15 -> 3 omitted).
    twelve = [
        FullEvent(f"tc{i}", "tool_call", "ls", {"tool_name": "Execute"}, None)
        for i in range(MAX_TOOL_CALLS)
    ]
    assert (
        diagnose_projection(_candidate([e.event_id for e in twelve]), twelve, None).max_tool_calls
        is False
    )
    fifteen = [
        FullEvent(f"tc{i}", "tool_call", "ls", {"tool_name": "Execute"}, None)
        for i in range(MAX_TOOL_CALLS + 3)
    ]
    cand_15 = _candidate([e.event_id for e in fifteen])
    clip_15 = diagnose_projection(cand_15, fifteen, None)
    proj_15 = build_projection(cand_15, fifteen, None)
    assert clip_15.max_tool_calls is True
    assert clip_15.tool_calls_total == MAX_TOOL_CALLS + 3
    assert clip_15.tool_calls_omitted == 3
    assert "... 3 tool call(s) omitted ..." in proj_15.text
    text_15 = diagnose_projection_text(proj_15.text)
    assert text_15.max_tool_calls is True
    assert text_15.tool_calls_omitted == 3

    # 8. Total chars clipped (MAX_CHARS = 24_000).
    cand_total = _candidate(["u1"], outcome_reason="r" * (MAX_CHARS + 50))
    ev_total = [FullEvent("u1", "user_msg", "short", None, None)]
    clip_total = diagnose_projection(cand_total, ev_total, None)
    proj_total = build_projection(cand_total, ev_total, None)
    assert clip_total.total_chars is True
    assert clip_total.raw_projection_chars > MAX_CHARS
    assert proj_total.text.endswith("\n... [projection cut]")
    assert diagnose_projection_text(proj_total.text).total_chars is True

    # 9. Next user chars clipped (judge-visible, not drafter-visible).
    next_over = FullEvent("nu1", "user_msg", "n" * (NEXT_USER_CHARS + 1), None, None)
    cand_next = _candidate(["u1"], next_user_event_id="nu1")
    ev_short = [FullEvent("u1", "user_msg", "short", None, None)]
    clip_next = diagnose_projection(cand_next, ev_short, next_over)
    proj_next = build_projection(cand_next, ev_short, next_over)
    assert clip_next.next_user_chars is True
    assert clip_next.any_clipped is True
    assert clip_next.drafter_clipped is False
    assert diagnose_projection_text(proj_next.text).next_user_chars is True


def test_reason_and_value_kind_classification():
    assert classify_retirement_reason("") == "no_reason_recorded"
    assert classify_retirement_reason("human admission review") == "no_reason_recorded"
    assert classify_retirement_reason("Tool output was truncated before the exit code") == (
        "projection_clipping"
    )
    assert classify_retirement_reason("Single-sentence compression lost the --direct caveat") == (
        "rule_compression"
    )
    assert (
        classify_retirement_reason("Omitted tool calls and over-simplified single-sentence rule")
        == "clipping_and_compression"
    )
    assert classify_retirement_reason("Hallucinated flag, factually wrong") == "ungrounded_or_false"
    assert classify_retirement_reason("Already enforced by ruff") == "already_enforced_or_routine"
    assert classify_retirement_reason("Team convention changed later") == "other_reason"

    assert classify_missing_value_kind("https://example.com/x") == "url"
    assert classify_missing_value_kind("PORT=9494") == "assignment"
    assert classify_missing_value_kind("--direct") == "flag"
    assert classify_missing_value_kind("$HOME") == "shell_var"
    assert classify_missing_value_kind("9494") == "number"
    assert classify_missing_value_kind("src/agent_memory/db.py") == "path"
    assert classify_missing_value_kind("ollama:gemma4:26b") == "colon_spec"
    assert classify_missing_value_kind("uv run pytest") == "command"
    assert classify_missing_value_kind("sql_literal") == "identifier"


def _snapshot_tree(root: Path) -> dict[str, str]:
    """Hash every regular file under root to verify strict read-only behavior."""
    hashes: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        rel = str(path.relative_to(root))
        if path.is_dir():
            hashes[rel + "/"] = "DIR"
        elif path.is_file():
            hashes[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def _capture_synthetic_turns(cfg) -> None:
    """Capture 8 synthetic turns hitting every projection bound + 1 unclipped turn."""
    base = datetime(2026, 11, 10, 12, 0, 0, tzinfo=UTC)
    records: list[Record] = []
    seq = 0

    def add(
        session: str,
        kind: str,
        content: str,
        *,
        payload: dict[str, Any] | None = None,
        parent_key: str | None = None,
    ) -> str:
        nonlocal seq
        seq += 1
        key = f"{session}-{seq}-{kind}"
        records.append(
            Record(
                agent_id="factory-droid",
                harness_session_id=session,
                kind=kind,
                source_key=key,
                parent_key=parent_key,
                content=content,
                payload=payload,
                ts=base + timedelta(seconds=seq),
                seq=seq,
                session=SessionInfo(project="synthetic-yield", started_at=base),
            )
        )
        return key

    # Turn 0 (unclipped)
    add("s0", "user_msg", "T0_UNCLIPPED check port 9494 PRIVATE_CANARY_TURN_777")
    add("s0", "assistant_msg", "Port 9494 is active.")
    add("s0", "outcome", "completed")

    # Turn 1 (clips user_chars > 1500)
    add("s1", "user_msg", "T1_USER_CLIP " + ("u" * (USER_CHARS + 50)))
    add("s1", "assistant_msg", "Confirmed config_a.toml is valid.")
    add("s1", "outcome", "completed")

    # Turn 2 (clips assistant_chars > 1500)
    add("s2", "user_msg", "T2_ASST_CLIP inspect build")
    add("s2", "assistant_msg", "Build uses port 9494. " + ("a" * (ASSISTANT_CHARS + 50)))
    add("s2", "outcome", "completed")

    # Turn 3 (clips tool_input_chars > 200; exact token PORT_7777_CFG sits past char 200!)
    add("s3", "user_msg", "T3_TOOL_IN_CLIP run script")
    tc3 = add(
        "s3",
        "tool_call",
        "run",
        payload={
            "tool_name": "Execute",
            "tool_input": {"command": ("x" * (TOOL_INPUT_CHARS + 30)) + " PORT_7777_CFG"},
        },
    )
    add("s3", "tool_result", "ok", payload={"is_error": False}, parent_key=tc3)
    add("s3", "assistant_msg", "Done.")
    add("s3", "outcome", "completed")

    # Turn 4 (clips ok_result_chars > 120; exact token ERR_CODE_9042 sits past char 120!)
    add("s4", "user_msg", "T4_OK_RES_CLIP check status")
    tc4 = add("s4", "tool_call", "check", payload={"tool_name": "Execute"})
    add(
        "s4",
        "tool_result",
        ("o" * (OK_RESULT_CHARS + 30)) + " ERR_CODE_9042",
        payload={"is_error": False},
        parent_key=tc4,
    )
    add("s4", "assistant_msg", "Checked.")
    add("s4", "outcome", "completed")

    # Turn 5 (clips err_result_chars > 300; port 9494 is in [2], lesson cites [1] + invents 9999)
    add("s5", "user_msg", "T5_ERR_RES_CLIP diagnose failure")
    tc5 = add("s5", "tool_call", "probe", payload={"tool_name": "Execute"})
    add(
        "s5",
        "tool_result",
        "port 9494 failed " + ("e" * (ERROR_RESULT_CHARS + 40)),
        payload={"is_error": True},
        parent_key=tc5,
    )
    add("s5", "assistant_msg", "Failed on port 9494.")
    add("s5", "outcome", "completed")

    # Turn 6 (clips max_tool_calls: 15 calls -> 3 middle omitted)
    add("s6", "user_msg", "T6_MAX_TOOLS_CLIP run batch")
    for idx in range(MAX_TOOL_CALLS + 3):
        tck = add("s6", "tool_call", f"step {idx}", payload={"tool_name": "Execute"})
        add("s6", "tool_result", f"ok {idx}", payload={"is_error": False}, parent_key=tck)
    add("s6", "assistant_msg", "Batch finished.")
    add("s6", "outcome", "completed")

    # Turn 7 (clips total_chars > 24_000 via long tool_name; also has short next_user)
    add("s7", "user_msg", "T7_TOTAL_CLIP inspect")
    tc7 = add(
        "s7",
        "tool_call",
        "ls",
        payload={"tool_name": "T" * (MAX_CHARS + 100)},
    )
    add("s7", "tool_result", "ok", payload={"is_error": False}, parent_key=tc7)
    add("s7", "assistant_msg", "Inspected.")
    add("s7", "outcome", "completed")

    with MemoryClient.from_config(cfg) as client:
        Writer(client, cfg.blob_dir, make_redactor(cfg)).write(records)


def _fit_yield_approver(
    cfg: Config,
    *,
    backend: str = "llm:synthetic",
    embedder: str = "ollama:synthetic",
    auto_eligible: bool = False,
) -> dict[str, Any]:
    def make_row(i: int, label: bool, split: str) -> dict[str, Any]:
        p = 0.95 if label else 0.1
        answers: dict[str, Any] = {
            gate: {"probabilities": {"yes": p, "no": 1.0 - p}}
            for gate in ("grounded", "faithful", "rule_supported")
        }
        answers["generalizable"] = {"probabilities": {"0": 0.05, "1": 0.9, "2": 0.05}}
        answers["enforced"] = {"probabilities": {"none": 0.95, "tooling": 0.05}}
        row = example_for(
            {
                "rule": f"Seed rule {i}.",
                "kind": "project_fact" if label else "process",
                "claims": [{"text": "Seed claim.", "cited": [1]}],
            },
            {"item_id": f"seed-{i}", "caller": "human"},
            {
                "run_id": "synthetic-seed",
                "backend": backend,
                "answers": answers,
                "thresholds": DEFAULT_THRESHOLDS,
                "projection_hash": f"seed-proj-{i}",
                "draft_hash": f"seed-draft-{i}",
            },
            [1.0, 0.0, 0.0] if label else [0.0, 1.0, 0.0],
            source=f"exp/seed/seed-{i}/drafter",
            label=label,
            split=split,
        )
        row["embedder"] = embedder
        return row

    store = AdmissionStore(cfg)
    rows = [make_row(i, i % 2 == 0, "calibration") for i in range(6)]
    if auto_eligible:
        rows.extend(make_row(i, i % 2 == 0, "held_out") for i in range(6, 46))
    write_jsonl(store.examples_path, rows)
    return fit_approver(cfg, backend=backend, embedder=embedder)


def _judge_json_reply(prompt: str, *, pass_gates: bool = True) -> dict[str, Any]:
    ids = re.findall(r'- id "([^"]+)"', prompt)
    if pass_gates:
        return {
            qid: {
                "answer": (
                    "none"
                    if qid in ("enforced", "category")
                    else "1"
                    if qid == "generalizable"
                    else "yes"
                ),
                "probability": 0.99,
            }
            for qid in ids
        }
    return {
        qid: {
            "answer": (
                "tooling"
                if qid == "enforced"
                else "none"
                if qid == "category"
                else "0"
                if qid == "generalizable"
                else "no"
            ),
            "probability": 0.99,
        }
        for qid in ids
    }


def test_end_to_end_yield_audit_clipping_exact_values_reasons_and_no_leaks(
    cfg, monkeypatch, capsys
):
    server = MemoryServer(cfg, export_interval_hours=0)
    server.start()
    try:
        _fit_yield_approver(cfg)
        _capture_synthetic_turns(cfg)

        lessons_by_marker = {
            "T0_UNCLIPPED": Lesson(
                rule="Use port 9494 for the local server.",
                kind="environment",
                claims=[Claim(text="Port 9494 is active.", cited=(1, 2))],
            ),
            "T1_USER_CLIP": Lesson(
                rule="Keep config_a.toml valid.",
                kind="project_fact",
                claims=[Claim(text="Confirmed config_a.toml.", cited=(2,))],
            ),
            "T2_ASST_CLIP": Lesson(
                rule="Build server uses port 9494.",
                kind="environment",
                claims=[Claim(text="Build uses port 9494.", cited=(2,))],
            ),
            "T3_TOOL_IN_CLIP": Lesson(
                rule="Pass PORT_7777_CFG when executing the script.",
                kind="tool_quirk",
                claims=[Claim(text="Tool input passed flag.", cited=(2,))],
            ),
            "T4_OK_RES_CLIP": Lesson(
                rule="Watch for ERR_CODE_9042 in status output.",
                kind="tool_quirk",
                claims=[Claim(text="Tool result returned code.", cited=(3,))],
            ),
            "T5_ERR_RES_CLIP": Lesson(
                rule="Retry port 9494 or fallback port 9999 on error.",
                kind="process",
                claims=[Claim(text="Diagnosis requested.", cited=(1,))],
            ),
            "T6_MAX_TOOLS_CLIP": Lesson(
                rule="Run the batch steps sequentially.",
                kind="process",
                claims=[Claim(text="Batch finished.", cited=(1,))],
            ),
            "T7_TOTAL_CLIP": Lesson(
                rule="Inspect workspace before running.",
                kind="process",
                claims=[Claim(text="Inspected workspace.", cited=(1,))],
            ),
        }

        def post_http(
            url: str, body: dict[str, Any], **kwargs: Any
        ) -> tuple[dict[str, Any], float]:
            if url.endswith("/api/embed"):
                return {"embeddings": [[1.0, 0.0, 0.0]]}, 1.0
            system = body["messages"][0]["content"]
            prompt = body["messages"][1]["content"]
            if "You write one lesson" in system:
                lesson = next(v for k, v in lessons_by_marker.items() if k in prompt)
                content: dict[str, Any] = {
                    "lesson": {
                        "rule": lesson.rule,
                        "kind": lesson.kind,
                        "claims": [claim.model_dump(mode="json") for claim in lesson.claims],
                    }
                }
            else:
                content = _judge_json_reply(prompt, pass_gates=True)
            return {"message": {"content": json.dumps(content)}, "model": "synthetic"}, 2500.0

        monkeypatch.setattr(endpoints, "post_json", post_http)

        result = run.run_day(cfg, day="2026-11-10", drafter="ollama:synthetic")
        assert result["processed"] == 8
        assert result["exact_values_failed"] == 3  # T3, T4, T5

        # Review 5 of 8 lessons (leaving T1, T2 quarantined and T7 for ledger retirement).
        review_plan = {
            "Use port 9494": ("y", ""),
            "PORT_7777_CFG": ("n", "Tool input was clipped before the parameter"),
            "ERR_CODE_9042": (
                "n",
                "Tool output was truncated/clipped PRIVATE_NOTE_CANARY_888",
            ),
            "fallback port 9999": (
                "n",
                "Single-sentence rule compression lost nuance and caveats",
            ),
            "batch steps sequentially": (
                "n",
                "Omitted tool calls and over-simplified single-sentence rule",
            ),
        }
        controller = ReviewController(cfg, "2026-11-10")
        while not controller.done:
            lesson_text = controller.screen().drafts[0].lesson
            matched = next((v for k, v in review_plan.items() if k in lesson_text), None)
            if matched is None:
                controller.apply(Action("skip"))
                continue
            choice, note = matched
            controller.apply(Action("answer", choice))
            if note:
                controller.apply(Action("note", note))
            controller.apply(Action("answer", "continue"))
            controller.apply(Action("answer", "save"))

        # Retire T7 directly via ledger memory_actions (simulating `mem review retire`),
        # with an explicit reason not present in reviews.jsonl.
        admitted_rows = [
            json.loads(line)
            for line in (cfg.home / "admission" / "days" / "2026-11-10" / "admitted.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        draft_rows = {
            json.loads(line)["item_id"]: json.loads(line)
            for line in (cfg.home / "admission" / "days" / "2026-11-10" / "drafts.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        }
        t7_mid = next(
            r["memory_id"]
            for r in admitted_rows
            if "Inspect workspace" in (draft_rows[r["item_id"]].get("rule") or "")
        )
        with MemoryClient.from_config(cfg) as client:
            plan = LifecyclePlan(client)
            plan.review(
                {
                    "action_id": stable_id("t7-direct-retire", "human"),
                    "memory_id": t7_mid,
                    "action": "retire",
                    "actor": HUMAN_AGENT,
                    "reason": "Already enforced by project linter PRIVATE_CANARY_RETIRE_555",
                }
            )
            client.insert(plan.rows)

        # Now guarantee NO HTTP calls and NO writes happen during `mem admit yield`.
        def fail_http(*args, **kwargs):
            raise AssertionError("yield audit must never make an HTTP/model call")

        monkeypatch.setattr(endpoints, "post_json", fail_http)
        before_files = _snapshot_tree(cfg.home / "admission")
        with MemoryClient.from_config(cfg) as client:
            before_counts = {
                table: client.query(f"SELECT count(*) FROM {table}")[1][0][0]
                for table in ("sessions", "events", "memories", "memory_actions", "retrievals")
            }

        args = ["--home", str(cfg.home), "--port", str(cfg.port), "admit", "yield"]
        assert main([*args, "--json"]) == 0
        raw_json = capsys.readouterr().out
        report = json.loads(raw_json)

        # Also check Rich terminal rendering output.
        assert main(args) == 0
        rich_text = capsys.readouterr().out

        # Strict read-only checks.
        assert _snapshot_tree(cfg.home / "admission") == before_files
        with MemoryClient.from_config(cfg) as client:
            after_counts = {
                table: client.query(f"SELECT count(*) FROM {table}")[1][0][0]
                for table in ("sessions", "events", "memories", "memory_actions", "retrievals")
            }
        assert after_counts == before_counts

        # Zero private session text / canary leakage in JSON or Rich output!
        for canary in (
            "PRIVATE_CANARY_TURN_777",
            "PRIVATE_NOTE_CANARY_888",
            "PRIVATE_CANARY_RETIRE_555",
            "PORT_7777_CFG",
            "ERR_CODE_9042",
            "fallback port 9999",
            "config_a.toml",
        ):
            assert canary not in raw_json
            assert canary not in rich_text

        # Verify version and scope.
        assert report["version"] == YIELD_AUDIT_VERSION
        assert report["scope"]["runs_audited"] == ["2026-11-10"]
        assert report["scope"]["ledger_queried"] is True

        # Verify exact projection clipping fractions (8 turns: T0 unclipped, T1..T7 hit 1 bound).
        clip = report["projection_clipping"]
        assert clip["measurement_source"] == "ledger_events"
        assert clip["total_turns"] == 8
        assert clip["any_clipped"] == {"count": 7, "total": 8, "fraction": pytest.approx(7 / 8)}
        assert clip["drafter_clipped"] == {"count": 7, "total": 8, "fraction": pytest.approx(7 / 8)}
        for bound_name in (
            "user_chars",
            "assistant_chars",
            "tool_input_chars",
            "ok_result_chars",
            "err_result_chars",
            "max_tool_calls",
            "total_chars",
        ):
            assert clip["bounds"][bound_name]["count"] == 1
            assert clip["bounds"][bound_name]["total"] == 8
            assert clip["bounds"][bound_name]["fraction"] == pytest.approx(1 / 8)
        assert clip["bounds"]["next_user_chars"]["count"] == 0
        assert clip["bounds"]["next_user_chars"]["fraction"] == 0.0
        assert clip["tool_call_details"]["omitted_tool_calls"] == 3
        assert clip["tool_call_details"]["total_tool_calls"] == 19  # 1+1+1+15+1

        # Verify exact-value verification failure rates and clipping origin!
        ev = report["exact_values"]
        assert ev["lessons"] == 8
        assert ev["declined"] == 0
        assert ev["checked"] == 8
        assert ev["passed"] == 5
        assert ev["failed"] == 3
        assert ev["failure_rate"] == pytest.approx(3 / 8)
        # Missing values:
        #   T3: PORT_7777_CFG -> clipped_from_raw_turn (1)
        #   T4: ERR_CODE_9042 -> clipped_from_raw_turn (1)
        #   T5: 9494 -> uncited_in_projection (1); 9999 -> absent_from_raw_turn (1)
        assert ev["missing_values_total"] == 4
        assert ev["missing_value_origin"]["clipped_from_raw_turn"] == 2
        assert ev["missing_value_origin"]["uncited_in_projection"] == 1
        assert ev["missing_value_origin"]["absent_from_raw_turn"] == 1
        assert ev["missing_value_origin"]["unverified_no_raw_events"] == 0
        assert ev["missing_value_origin"]["clipped_loss_rate"] == pytest.approx(2 / 4)
        assert ev["missing_value_kinds"] == {"identifier": 2, "number": 2}
        # Clipping correlation: 3 of 7 clipped turns failed; 0 of 1 unclipped turns failed.
        corr = ev["clipping_correlation"]
        assert corr["clipped_turns"] == {
            "checked": 7,
            "failed": 3,
            "failure_rate": pytest.approx(3 / 7),
        }
        assert corr["unclipped_turns"] == {
            "checked": 1,
            "failed": 0,
            "failure_rate": 0.0,
        }
        assert corr["failed_on_clipped_turns"] == {
            "count": 3,
            "total": 3,
            "fraction": 1.0,
        }
        assert corr["failed_by_bound"]["tool_input_chars"] == 1
        assert corr["failed_by_bound"]["ok_result_chars"] == 1
        assert corr["failed_by_bound"]["err_result_chars"] == 1

        # Verify human review & retirement reasons (1 approved + 5 retired = 6 reviewed).
        hr = report["human_review"]
        assert hr["reviewed_total"] == 6
        assert hr["approved"] == 1
        assert hr["retired_or_rejected"] == 5
        assert hr["unclear"] == 0
        assert hr["retirement_rate"] == pytest.approx(5 / 6)
        assert hr["retired_with_reason"] == 5
        assert hr["reason_categories"] == {
            "projection_clipping": 2,
            "rule_compression": 1,
            "clipping_and_compression": 1,
            "ungrounded_or_false": 0,
            "already_enforced_or_routine": 1,
            "other_reason": 0,
            "no_reason_recorded": 0,
        }
        assert hr["attribution"]["projection_clipping"]["count"] == 3
        assert hr["attribution"]["projection_clipping"]["fraction_of_retired"] == pytest.approx(
            3 / 5
        )
        assert hr["attribution"]["rule_compression"]["count"] == 2
        assert hr["attribution"]["rule_compression"]["fraction_of_retired"] == pytest.approx(2 / 5)
        assert hr["attribution"]["clipping_or_compression"]["count"] == 4
        assert hr["attribution"]["clipping_or_compression"]["fraction_of_retired"] == pytest.approx(
            4 / 5
        )
        assert hr["structural_correlates"]["retired_with_exact_value_failure"] == {
            "count": 3,
            "total": 5,  # All 5 retired memories (including T7 via memory_actions) map to exact_ok
            "fraction": pytest.approx(3 / 5),
        }
        assert hr["structural_correlates"]["retired_on_clipped_turn"] == {
            "count": 5,
            "total": 5,
            "fraction": 1.0,
        }
        assert hr["structural_correlates"]["approved_on_clipped_turn"] == {
            "count": 0,
            "total": 1,
            "fraction": 0.0,
        }

        # Verify model-call cost and yield per hour!
        # Drafter: 8 * 2500ms = 20s; Judge: 8 * (2500ms + 2500ms) = 40s -> Total = 60s = 1/60 hour!
        yc = report["yield_and_cost"]
        assert yc["processed_turns"] == 8
        assert yc["model_calls"]["drafter"] == 8
        assert yc["model_calls"]["judge"] == 16
        assert yc["model_calls"]["embedding"] == 8
        assert yc["model_calls"]["total"] == 32
        assert yc["model_calls"]["missing_latency_rows"] == 0
        assert yc["model_calls"]["embedding_latency_recorded"] is False
        assert yc["timing"]["drafter_seconds"] == pytest.approx(20.0)
        assert yc["timing"]["judge_seconds"] == pytest.approx(40.0)
        assert yc["timing"]["embedding_seconds"] is None
        assert yc["timing"]["model_call_seconds"] == pytest.approx(60.0)
        assert yc["timing"]["model_call_hours"] == pytest.approx(60.0 / 3600.0)
        assert yc["memories"] == {
            "status_source": "ledger",
            "admitted_unique": 8,
            "approved_active": 1,
            "quarantined": 2,
            "retired": 5,
            "other_status": 0,
            "duplicate_confirmations": 0,
            "discarded_turns": 0,
        }
        assert yc["yield_metrics"]["admitted_per_model_hour"] == pytest.approx(8 * 60.0)
        assert yc["yield_metrics"]["approved_per_model_hour"] == pytest.approx(1 * 60.0)
        assert yc["yield_metrics"]["turns_per_admitted_memory"] == pytest.approx(1.0)
        assert yc["yield_metrics"]["turns_per_approved_memory"] == pytest.approx(8.0)
        assert yc["yield_metrics"]["model_calls_per_admitted_memory"] == pytest.approx(4.0)
        assert yc["yield_metrics"]["model_calls_per_approved_memory"] == pytest.approx(32.0)
        assert yc["yield_metrics"]["seconds_per_admitted_memory"] == pytest.approx(60.0 / 8)
        assert yc["yield_metrics"]["seconds_per_approved_memory"] == pytest.approx(60.0)
        base = yc["zero_llm_capture_baseline"]
        assert base["model_calls"] == 0
        assert base["model_call_seconds"] == 0.0
        assert base["captured_turns"] == 8
        assert base["captured_events"] > 0
        assert base["events_preserved_fraction"] == 1.0
        assert base["unclipped_turns_fraction"] == 1.0

        # Verify Rich tables rendered all major sections.
        assert "Projection Clipping" in rich_text
        assert "Exact-Value Verification" in rich_text
        assert "Human Review" in rich_text
        assert "Zero-LLM Capture" in rich_text
    finally:
        server.stop()

    # After stopping the server, `--direct` must produce the exact same report read-only!
    before_db = _snapshot_tree(cfg.home)
    assert main(["--home", str(cfg.home), "admit", "yield", "--direct", "--json"]) == 0
    direct_report = json.loads(capsys.readouterr().out)
    assert direct_report == report
    assert _snapshot_tree(cfg.home) == before_db


def test_empty_home_and_missing_latencies_never_coerce_to_zero_or_mutate(cfg, monkeypatch, capsys):
    def fail_http(*args, **kwargs):
        raise AssertionError("yield audit must never make an HTTP/model call")

    monkeypatch.setattr(endpoints, "post_json", fail_http)

    # 1. Empty home with NO admission directory: must NOT create `<home>/admission`!
    assert not (cfg.home / "admission").exists()
    before_empty = _snapshot_tree(cfg.home)
    assert main(["--home", str(cfg.home), "admit", "yield", "--direct", "--json"]) == 0
    empty = json.loads(capsys.readouterr().out)
    assert not (cfg.home / "admission").exists()
    assert _snapshot_tree(cfg.home) == before_empty

    assert empty["projection_clipping"]["total_turns"] == 0
    assert empty["projection_clipping"]["any_clipped"]["fraction"] is None
    assert all(b["fraction"] is None for b in empty["projection_clipping"]["bounds"].values())
    assert empty["exact_values"]["failure_rate"] is None
    assert empty["human_review"]["retirement_rate"] is None
    assert empty["yield_and_cost"]["timing"]["model_call_seconds"] == 0.0
    assert empty["yield_and_cost"]["yield_metrics"]["admitted_per_model_hour"] is None
    assert empty["yield_and_cost"]["yield_metrics"]["approved_per_model_hour"] is None
    assert empty["yield_and_cost"]["zero_llm_capture_baseline"]["captured_turns"] == 0
    assert empty["yield_and_cost"]["zero_llm_capture_baseline"]["events_preserved_fraction"] is None

    # 2. Run with missing `latency_ms` on draft and verdict -> None, NOT 0!
    day_dir = cfg.home / "admission" / "days" / "2026-11-11"
    (day_dir / "verdicts").mkdir(parents=True)
    (day_dir / "projections").mkdir(parents=True)
    (day_dir / "run.json").write_text(
        json.dumps(
            {
                "run_id": "2026-11-11",
                "mode": "shadow",
                "created_at": "2026-11-11T00:00:00+00:00",
                "approver": {"backend": "llm:gemma4:26b", "embedder": "ollama:nomic-embed-text"},
            }
        ),
        encoding="utf-8",
    )
    (day_dir / "items.jsonl").write_text(
        json.dumps({"item_id": "i1", "event_ids": ["e1"]}) + "\n", encoding="utf-8"
    )
    (day_dir / "projections" / "i1.txt").write_text(
        "Coding-agent turn. tool_calls=0 tool_errors=0\n[1] ASSISTANT (final): ok\n",
        encoding="utf-8",
    )
    # Missing latency_ms on draft and verdict!
    (day_dir / "drafts.jsonl").write_text(
        json.dumps(
            {
                "item_id": "i1",
                "drafter": "ollama:gemma4:26b",
                "declined": False,
                "rule": "Keep it simple.",
                "lesson": "Keep it simple.",
                "claims": [{"text": "ok", "cited": [1]}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (day_dir / "verdicts" / "llm_gemma4_26b.jsonl").write_text(
        json.dumps(
            {
                "item_id": "i1",
                "drafter": "ollama:gemma4:26b",
                "backend": "llm:gemma4:26b",
                "has_draft": True,
                "declined": False,
                "stage_a_reused": False,
                "answers": {},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (day_dir / "admitted.jsonl").write_text(
        json.dumps({"item_id": "i1", "action": "write", "memory_id": "m1"}) + "\n",
        encoding="utf-8",
    )

    before_missing = _snapshot_tree(day_dir)
    report = yield_audit(cfg, day="2026-11-11", no_ledger=True)
    assert _snapshot_tree(day_dir) == before_missing

    tm = report["yield_and_cost"]["timing"]
    mc = report["yield_and_cost"]["model_calls"]
    ym = report["yield_and_cost"]["yield_metrics"]
    assert mc["drafter"] == 1
    assert mc["judge"] == 2
    assert mc["missing_latency_rows"] == 2
    assert tm["drafter_seconds"] is None
    assert tm["judge_seconds"] is None
    assert tm["model_call_seconds"] is None
    assert tm["model_call_hours"] is None
    assert tm["partial_recorded_model_seconds"] is None
    assert ym["admitted_per_model_hour"] is None
    assert ym["approved_per_model_hour"] is None
    assert ym["seconds_per_admitted_memory"] is None

    buf = io.StringIO()
    render_yield_audit(report, console=Console(file=buf, force_terminal=False, width=120))
    rendered = buf.getvalue()
    assert "n/a" in rendered

    # Confirm DB has zero rows touched
    con = open_direct(cfg.db_path, read_only=True)
    try:
        assert con.execute("SELECT count(*) FROM memories").fetchone() == (0,)
    finally:
        con.close()


def test_standalone_judge_run_no_ledger_and_cli_option_guards(cfg, tmp_path, capsys):
    from tests.test_judge import synthetic_run

    exp = synthetic_run(tmp_path / "exp-audit", n=2)
    items = exp.items()
    i0, i1 = items[0]["item_id"], items[1]["item_id"]
    exp.write_projection(
        i0,
        "Coding-agent turn. project=p session_started_by=human closed_by=outcome "
        "outcome=completed tool_calls=15 tool_errors=0\n"
        "[1] REQUEST (human): Fix build\n"
        "[2] TOOL CALL Execute: run…\n"
        "... 3 tool call(s) omitted ...\n"
        "[3] ASSISTANT (final): Done.\n",
    )
    exp.write_projection(
        i1,
        "Coding-agent turn. project=p session_started_by=human closed_by=outcome "
        "outcome=completed tool_calls=1 tool_errors=0\n"
        "[1] REQUEST (human): Check port 9494\n"
        "[2] ASSISTANT (final): Uses port 9494.\n",
    )
    d0 = Draft.from_lesson(
        i0,
        Lesson(
            rule="Use --strict-flag with port 8888.",
            kind="tool_quirk",
            claims=[Claim(text="Build failed.", cited=(1, 2))],
        ),
        drafter="ollama:m",
        model_snapshot="m",
        latency_ms=1000.0,
    ).to_dict()
    d1 = Draft.from_lesson(
        i1,
        Lesson(
            rule="Use port 9494 for local server.",
            kind="environment",
            claims=[Claim(text="Uses port 9494.", cited=(2,))],
        ),
        drafter="ollama:m",
        model_snapshot="m",
        latency_ms=2000.0,
    ).to_dict()
    exp.write_jsonl(exp.drafts_path, [d0, d1])
    # Update verdicts latencies: llm:ref = 3000ms each (6s total); rules = 0 LLM calls.
    llm_verdicts = exp.read_jsonl(exp.verdicts_path("llm:ref"))
    for row in llm_verdicts:
        row["latency_ms"] = 3000.0
    exp.write_jsonl(exp.verdicts_path("llm:ref"), llm_verdicts)

    # Human labels with rejection reason on i0 and approval on i1.
    labels = exp.read_jsonl(exp.labels_path)
    for row in labels:
        if row["item_id"] == i0:
            row["drafts"]["ollama:m"]["store_exact"] = False
            row["note"] = "Omitted tool calls clipped the exact flag"
        else:
            row["drafts"]["ollama:m"]["store_exact"] = True
            row["note"] = ""
    exp.write_jsonl(exp.labels_path, labels)

    before = _snapshot_tree(exp.root)
    assert (
        main(
            [
                "--home",
                str(cfg.home),
                "admit",
                "yield",
                "--run",
                str(exp.root),
                "--no-ledger",
                "--json",
            ]
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert _snapshot_tree(exp.root) == before

    assert report["scope"]["ledger_queried"] is False
    assert report["projection_clipping"]["measurement_source"] == "projection_text"
    assert report["projection_clipping"]["total_turns"] == 2
    assert report["projection_clipping"]["bounds"]["max_tool_calls"]["count"] == 1
    assert report["projection_clipping"]["bounds"]["tool_input_chars"]["count"] == 1
    assert report["projection_clipping"]["any_clipped"]["fraction"] == pytest.approx(0.5)
    assert report["exact_values"]["failed"] == 1
    assert report["exact_values"]["failure_rate"] == pytest.approx(0.5)
    assert report["human_review"]["approved"] == 1
    assert report["human_review"]["retired_or_rejected"] == 1
    assert report["human_review"]["reason_categories"]["projection_clipping"] == 1
    # rules verdicts contribute 0 judge calls; llm:ref verdicts contribute 2 * 2 = 4 calls.
    assert report["yield_and_cost"]["model_calls"]["drafter"] == 2
    assert report["yield_and_cost"]["model_calls"]["judge"] == 4
    assert report["yield_and_cost"]["timing"]["drafter_seconds"] == pytest.approx(3.0)
    assert report["yield_and_cost"]["timing"]["judge_seconds"] == pytest.approx(6.0)
    assert report["yield_and_cost"]["timing"]["model_call_seconds"] == pytest.approx(9.0)

    # Guard mutually exclusive CLI flags.
    assert (
        main(
            [
                "--home",
                str(cfg.home),
                "admit",
                "yield",
                "--day",
                "2026-11-10",
                "--run",
                str(exp.root),
            ]
        )
        != 0
    )
    capsys.readouterr()
    assert main(["--home", str(cfg.home), "admit", "yield", "--direct", "--no-ledger"]) != 0
    capsys.readouterr()


def test_fetch_captured_candidates_supports_summary_and_legacy_sessions_tables(
    live_cfg, live_client, tmp_path
):
    from agent_memory.capture.pipeline import deliver

    t0 = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)
    records = [
        Record(
            agent_id="oh-my-pi",
            harness_session_id="yield-omp-1",
            kind="session_start",
            ts=t0,
            source_key="start",
            role="harness",
            session=SessionInfo(project="demo"),
        ),
        Record(
            agent_id="oh-my-pi",
            harness_session_id="yield-omp-1",
            kind="user_msg",
            ts=t0 + timedelta(seconds=1),
            source_key="u1",
            role="user",
            content="interrupted",
            session=SessionInfo(project="demo"),
        ),
        Record(
            agent_id="oh-my-pi",
            harness_session_id="yield-omp-1",
            kind="assistant_msg",
            ts=t0 + timedelta(seconds=2),
            source_key="a1",
            role="assistant",
            content="Continuing as asked.",
            session=SessionInfo(project="demo"),
        ),
        Record(
            agent_id="oh-my-pi",
            harness_session_id="yield-omp-1",
            kind="outcome",
            ts=t0 + timedelta(seconds=3),
            source_key="turn:u1",
            role="harness",
            content="stop",
            payload={
                "closed_by": "session_stop",
                "outcome_status": "completed",
                "result_kind": "text",
                "stop_reason": "stop",
            },
            session=SessionInfo(project="demo"),
        ),
        Record(
            agent_id="factory-droid",
            harness_session_id="yield-droid-1",
            kind="session_start",
            ts=t0 + timedelta(seconds=10),
            source_key="start",
            role="harness",
            session=SessionInfo(project="demo"),
        ),
        Record(
            agent_id="factory-droid",
            harness_session_id="yield-droid-1",
            kind="user_msg",
            ts=t0 + timedelta(seconds=11),
            source_key="du1",
            role="user",
            content="interrupted",
            session=SessionInfo(project="demo"),
        ),
        Record(
            agent_id="factory-droid",
            harness_session_id="yield-droid-1",
            kind="assistant_msg",
            ts=t0 + timedelta(seconds=12),
            source_key="da1",
            role="assistant",
            content="Stopped.",
            session=SessionInfo(project="demo"),
        ),
        Record(
            agent_id="factory-droid",
            harness_session_id="yield-droid-1",
            kind="outcome",
            ts=t0 + timedelta(seconds=13),
            source_key="turn:du1",
            role="harness",
            content="cancelled",
            payload={"resultKind": None, "outcome_status": "cancelled"},
            session=SessionInfo(project="demo"),
        ),
    ]
    assert deliver(live_cfg, records).written is not None

    # Summary table path (migration 0009+): oh-my-pi "interrupted" yields 1 candidate; Droid 0.
    summary_report = yield_audit(live_cfg)
    summary_base = summary_report["yield_and_cost"]["zero_llm_capture_baseline"]
    assert summary_base["captured_turns"] == 1
    assert summary_base["captured_events"] == len(records)
    assert summary_report["projection_clipping"]["total_turns"] == 1

    # Legacy table path: a real pre-0009 database seeded via migrations 1..8 only.
    legacy_cfg = Config(home=tmp_path / "legacy-yield")
    legacy_cfg.home.mkdir(mode=0o700)
    legacy_cfg.blob_dir.mkdir(mode=0o700)
    _, sess_rows = live_client.query(
        "SELECT session_id::VARCHAR, agent_id, harness_session_id, model, scope, project, "
        "started_at, capture_completeness, metadata::JSON::VARCHAR "
        "FROM sessions WHERE harness_session_id IN ('yield-omp-1', 'yield-droid-1')"
    )
    _, ev_rows = live_client.query(
        "SELECT e.event_id::VARCHAR, e.session_id::VARCHAR, e.ts, e.seq, e.kind, e.role, "
        "e.content, e.payload::JSON::VARCHAR, e.parent_event_id::VARCHAR, "
        "e.truncated, e.blob_ref "
        "FROM events e JOIN sessions s USING (session_id) "
        "WHERE s.harness_session_id IN ('yield-omp-1', 'yield-droid-1') ORDER BY e.ts, e.seq"
    )
    con = duckdb.connect(str(legacy_cfg.db_path))
    try:
        seed_migrations_through(con, 8)
        assert con.execute("SELECT max(version) FROM schema_migrations").fetchone() == (8,)
        insert_rows(
            con,
            {
                "sessions": [
                    {
                        "session_id": r[0],
                        "agent_id": r[1],
                        "harness_session_id": r[2],
                        "model": r[3],
                        "scope": r[4],
                        "project": r[5],
                        "started_at": r[6],
                        "capture_completeness": r[7],
                        "metadata": json.loads(r[8]) if r[8] is not None else None,
                    }
                    for r in sess_rows
                ],
                "events": [
                    {
                        "event_id": r[0],
                        "session_id": r[1],
                        "ts": r[2],
                        "seq": r[3],
                        "kind": r[4],
                        "role": r[5],
                        "content": r[6],
                        "payload": json.loads(r[7]) if r[7] is not None else None,
                        "parent_event_id": r[8],
                        "truncated": r[9],
                        "blob_ref": r[10],
                    }
                    for r in ev_rows
                ],
            },
        )
    finally:
        con.close()

    legacy_report = yield_audit(legacy_cfg, direct=True)
    legacy_base = legacy_report["yield_and_cost"]["zero_llm_capture_baseline"]
    assert legacy_base["captured_turns"] == 1
    assert legacy_base["captured_events"] == len(records)
    assert legacy_report["projection_clipping"]["total_turns"] == 1


def test_yield_audit_auto_mode_duplicates_declined_discards_unclear_near_limit_and_no_ledger(
    cfg, monkeypatch
):
    server = MemoryServer(cfg, export_interval_hours=0)
    server.start()
    try:
        _fit_yield_approver(cfg, auto_eligible=True)
        assert (
            main(["--home", str(cfg.home), "--port", str(cfg.port), "admit", "enable", "--auto"])
            == 0
        )

        base = datetime(2026, 11, 12, 12, 0, 0, tzinfo=UTC)
        records: list[Record] = []
        seq = 0

        def add_turn(session: str, user_text: str, asst_text: str) -> None:
            nonlocal seq
            for kind, content in (
                ("user_msg", user_text),
                ("assistant_msg", asst_text),
                ("outcome", "completed"),
            ):
                seq += 1
                records.append(
                    Record(
                        agent_id="factory-droid",
                        harness_session_id=session,
                        kind=kind,
                        source_key=f"{session}-{seq}-{kind}",
                        content=content,
                        ts=base + timedelta(seconds=seq),
                        seq=seq,
                        session=SessionInfo(project="auto-yield", started_at=base),
                    )
                )

        # 1. Duplicate pair (same rule drafted twice -> 1 unique memory + 1 duplicate confirmation).
        add_turn("d1", "DUP_ONE setup", "Use port 9494.")
        add_turn("d2", "DUP_TWO setup", "Use port 9494.")
        # 2. Declined draft ({"lesson": null}).
        add_turn("dec", "DECLINED_TURN routine", "Everything succeeded.")
        # 3. Judge-discarded turn.
        add_turn("disc", "DISCARD_TURN low quality", "Minor edit.")
        # 4. Near-limit (>=270 chars) rule that will be retired in human review.
        add_turn("long", "LONG_RULE_TURN check", "Port 9494 confirmed.")
        # 5. Clipped turn with exact-value failure that human approves.
        add_turn("clip_app", "CLIP_APPROVE_TURN " + ("u" * (USER_CHARS + 40)), "Uses port 9494.")
        # 6. Unclear human review (leaves ledger active/auto-approved or quarantined).
        add_turn("unc", "UNCLEAR_TURN check", "Port 9494 noted.")
        # 7. Unreviewed review-band/low-similarity turn (stays quarantined even in auto mode).
        add_turn("quar", "QUAR_TURN check", "Port 9494 noted.")

        with MemoryClient.from_config(cfg) as client:
            Writer(client, cfg.blob_dir, make_redactor(cfg)).write(records)

        long_rule = (
            "Always verify port 9494 and confirm every local service constraint carefully before "
            "starting any migration or running background database maintenance because repeated "
            "retries against an unmigrated database leave partial state and require manual "
            "intervention across sessions."
        )
        assert len(long_rule) >= 270
        dup_rule = "Use port 9494 for the local memory daemon."
        clip_fail_rule = "Connect via port 8888 when checking the local memory daemon."
        unclear_rule = "Prefer explicit port 9494 checks before starting jobs."
        quar_rule = "Keep port 9494 dedicated to local Quack traffic."

        def post_http(
            url: str, body: dict[str, Any], **kwargs: Any
        ) -> tuple[dict[str, Any], float]:
            if url.endswith("/api/embed"):
                emb = [0.0, 0.0, 1.0] if quar_rule in body["input"] else [1.0, 0.0, 0.0]
                return {"embeddings": [emb]}, 1.0
            system = body["messages"][0]["content"]
            prompt = body["messages"][1]["content"]
            if "You write one lesson" in system:
                if "DECLINED_TURN" in prompt:
                    content: dict[str, Any] = {"lesson": None}
                elif "DUP_ONE" in prompt or "DUP_TWO" in prompt:
                    content = {
                        "lesson": {
                            "rule": dup_rule,
                            "kind": "environment",
                            "claims": [{"text": "Port 9494 is used.", "cited": [2]}],
                        }
                    }
                elif "DISCARD_TURN" in prompt:
                    content = {
                        "lesson": {
                            "rule": "Discardable trivial note.",
                            "kind": "process",
                            "claims": [{"text": "Minor edit.", "cited": [2]}],
                        }
                    }
                elif "LONG_RULE_TURN" in prompt:
                    content = {
                        "lesson": {
                            "rule": long_rule,
                            "kind": "process",
                            "claims": [{"text": "Port 9494 confirmed.", "cited": [2]}],
                        }
                    }
                elif "CLIP_APPROVE_TURN" in prompt:
                    content = {
                        "lesson": {
                            "rule": clip_fail_rule,
                            "kind": "environment",
                            "claims": [{"text": "Uses port 9494.", "cited": [2]}],
                        }
                    }
                elif "UNCLEAR_TURN" in prompt:
                    content = {
                        "lesson": {
                            "rule": unclear_rule,
                            "kind": "environment",
                            "claims": [{"text": "Port 9494 noted.", "cited": [2]}],
                        }
                    }
                elif "QUAR_TURN" in prompt:
                    content = {
                        "lesson": {
                            "rule": quar_rule,
                            "kind": "environment",
                            "claims": [{"text": "Port 9494 noted.", "cited": [2]}],
                        }
                    }
                else:
                    raise AssertionError(f"unexpected prompt: {prompt!r}")
            else:
                pass_gates = "DISCARD_TURN" not in prompt
                content = _judge_json_reply(prompt, pass_gates=pass_gates)
            return {"message": {"content": json.dumps(content)}, "model": "synthetic"}, 100.0

        monkeypatch.setattr(endpoints, "post_json", post_http)
        res = run.run_day(cfg, day="2026-11-12", drafter="ollama:synthetic")
        assert res["processed"] == 8
        assert res["mode"] == "auto"

        # Review 3 items: approve clipped exact-value-failing item, retire >=270-char item,
        # mark one unclear, and leave the duplicate auto-approved + quarantined item unreviewed.
        decisions = {
            "port 8888": ("y", ""),
            "manual intervention across sessions": ("n", "Too verbose and single-sentence cramped"),
            "explicit port 9494 checks": ("u", ""),
        }
        controller = ReviewController(cfg, "2026-11-12", discards=0)
        while not controller.done:
            lesson_text = controller.screen().drafts[0].lesson
            matched = next((v for k, v in decisions.items() if k in lesson_text), None)
            if matched is None:
                controller.apply(Action("skip"))
                continue
            choice, note = matched
            controller.apply(Action("answer", choice))
            if note:
                controller.apply(Action("note", note))
            controller.apply(Action("answer", "continue"))
            controller.apply(Action("answer", "save"))

        ledger_report = yield_audit(cfg, day="2026-11-12")
        noleg_report = yield_audit(cfg, day="2026-11-12", no_ledger=True)

        for rep in (ledger_report, noleg_report):
            assert rep["exact_values"]["declined"] == 1
            mem = rep["yield_and_cost"]["memories"]
            assert mem["duplicate_confirmations"] == 1
            assert mem["discarded_turns"] == 2  # declined + judge discard
            assert mem["admitted_unique"] == 5
            assert mem["approved_active"] == 3  # dup_rule (auto), clip_fail (y), unclear (auto)
            assert mem["retired"] == 1  # long_rule (n)
            assert mem["quarantined"] == 1  # quar_rule (review action -> not auto-approved)

            hr = rep["human_review"]
            assert hr["approved"] == 1
            assert hr["retired_or_rejected"] == 1
            assert hr["unclear"] == 1
            corr = hr["structural_correlates"]
            assert corr["approved_with_exact_value_failure"] == {
                "count": 1,
                "total": 1,
                "fraction": 1.0,
            }
            assert corr["approved_on_clipped_turn"] == {
                "count": 1,
                "total": 1,
                "fraction": 1.0,
            }
            assert corr["retired_near_rule_char_limit"] == {
                "count": 1,
                "total": 1,
                "fraction": 1.0,
            }

        assert ledger_report["yield_and_cost"]["memories"]["status_source"] == "ledger"
        assert noleg_report["yield_and_cost"]["memories"]["status_source"] == "run_files"
    finally:
        server.stop()


def test_yield_audit_run_dir_resolves_ledger_event_ids_and_blobs(cfg, tmp_path):
    # Create a turn with BOTH a blob-backed user_msg and a blob-backed tool_result (>16 KiB).
    server = MemoryServer(cfg, export_interval_hours=0)
    server.start()
    try:
        base = datetime(2026, 11, 13, 10, 0, 0, tzinfo=UTC)
        big_user = "BLOB_USER_PREFIX " + ("u" * (blobs.BLOB_THRESHOLD + 256))
        big_result = ("o" * (blobs.BLOB_THRESHOLD + 256)) + " BLOB_TOKEN_9876"
        records = [
            Record(
                agent_id="factory-droid",
                harness_session_id="blob-sess",
                kind="user_msg",
                source_key="u1",
                content=big_user,
                ts=base,
                seq=1,
                session=SessionInfo(project="blob-proj", started_at=base),
            ),
            Record(
                agent_id="factory-droid",
                harness_session_id="blob-sess",
                kind="tool_call",
                source_key="tc1",
                content="inspect",
                payload={"tool_name": "Execute"},
                ts=base + timedelta(seconds=1),
                seq=2,
                session=SessionInfo(project="blob-proj", started_at=base),
            ),
            Record(
                agent_id="factory-droid",
                harness_session_id="blob-sess",
                kind="tool_result",
                source_key="tr1",
                parent_key="tc1",
                content=big_result,
                payload={"is_error": False},
                ts=base + timedelta(seconds=2),
                seq=3,
                session=SessionInfo(project="blob-proj", started_at=base),
            ),
            Record(
                agent_id="factory-droid",
                harness_session_id="blob-sess",
                kind="assistant_msg",
                source_key="a1",
                content="Inspected output.",
                ts=base + timedelta(seconds=3),
                seq=4,
                session=SessionInfo(project="blob-proj", started_at=base),
            ),
            Record(
                agent_id="factory-droid",
                harness_session_id="blob-sess",
                kind="outcome",
                source_key="o1",
                content="completed",
                ts=base + timedelta(seconds=4),
                seq=5,
                session=SessionInfo(project="blob-proj", started_at=base),
            ),
        ]
        with MemoryClient.from_config(cfg) as client:
            Writer(client, cfg.blob_dir, make_redactor(cfg)).write(records)
            _, ev_rows = client.query(
                "SELECT event_id::VARCHAR, session_id::VARCHAR, kind, truncated, blob_ref "
                "FROM events ORDER BY seq"
            )
    finally:
        server.stop()

    event_ids = [str(r[0]) for r in ev_rows]
    session_id = str(ev_rows[0][1])
    by_kind = {str(r[2]): (bool(r[3]), r[4]) for r in ev_rows}
    assert by_kind["user_msg"][0] is True
    assert by_kind["user_msg"][1] is not None
    assert by_kind["tool_result"][0] is True
    assert by_kind["tool_result"][1] is not None

    # Build a standalone --run judge directory whose item_id does NOT match the ledger candidate's
    # deterministic item_id, forcing yield_audit to resolve raw events + blobs via item event_ids.
    exp = RunStore(Config(home=tmp_path / "ext-home"), "ext-blob-run")
    exp.create({"questions_version": "questions_v4"})
    ext_iid = "external-run-item-blob-1"
    exp.write_jsonl(
        exp.items_path,
        [
            {
                "item_id": ext_iid,
                "session_id": session_id,
                "project": "blob-proj",
                "turn_event_id": event_ids[0],
                "event_ids": event_ids,
                "outcome_reason": "completed",
                "flags": ["T0"],
                "stratum": "T0",
            }
        ],
    )
    exp.write_projection(
        ext_iid,
        "Coding-agent turn. tool_calls=1 tool_errors=0\n"
        "[1] REQUEST (human): BLOB_USER_PREFIX uuuu…\n"
        "[2] TOOL CALL Execute: inspect\n"
        "[3] TOOL RESULT (ok): oooo…\n"
        "[4] ASSISTANT (final): Inspected output.\n",
    )
    draft = Draft.from_lesson(
        ext_iid,
        Lesson(
            rule="Check BLOB_TOKEN_9876 in the inspect output.",
            kind="tool_quirk",
            claims=[Claim(text="Tool result held the token.", cited=(3,))],
        ),
        drafter="ollama:m",
        model_snapshot="m",
        latency_ms=500.0,
    ).to_dict()
    exp.write_jsonl(exp.drafts_path, [draft])

    report = yield_audit(cfg, run_dir=exp.root, direct=True)
    ev = report["exact_values"]
    assert ev["failed"] == 1
    assert ev["missing_values_total"] == 1
    # BLOB_TOKEN_9876 was past the 16 KiB blob threshold in tool_result, so only blob lookup
    # via the missing_run_items event_ids path can classify it as clipped_from_raw_turn.
    assert ev["missing_value_origin"]["clipped_from_raw_turn"] == 1
    assert ev["missing_value_origin"]["absent_from_raw_turn"] == 0
    assert ev["clipping_correlation"]["failed_by_bound"]["user_chars"] == 1
    assert ev["clipping_correlation"]["failed_by_bound"]["ok_result_chars"] == 1
