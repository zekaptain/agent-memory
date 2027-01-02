"""Tests for blind trial grading and post-grading memory-use attribution (MEM-25)."""

from __future__ import annotations

import contextlib
import errno
import fcntl
import io
import json
import os
import pty
import select
import shutil
import struct
import subprocess
import sys
import termios
import time
from itertools import pairwise
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from agent_memory.capture.pipeline import deliver
from agent_memory.capture.record import Record, SessionInfo, now
from agent_memory.cli import app
from agent_memory.config import Config
from agent_memory.db import MemoryServer, initialize_home
from agent_memory.judge import label_build
from agent_memory.judge.label_controller import Action, Screen
from agent_memory.judge.label_frontend import PlainFrontend, encode_frame
from agent_memory.judge.label_questions import Option
from agent_memory.judge.store import JudgeError, sole_writer
from agent_memory.mcp_server.tools import MemoryTools
from agent_memory.smoke import free_port
from agent_memory.usefulness import (
    EVIDENCE_IN_MEMORY_SET_VALUES,
    EVIDENCE_RETRIEVED_VALUES,
    GRADE_FAILURE_CATEGORIES,
    BlindGradingController,
    HarnessInvocation,
    HarnessResult,
    MemoryAttributionController,
    ScriptedHarnessAdapter,
    ToolCallRecord,
    TrialConfig,
    TrialGradingTarget,
    UsefulnessError,
    UsefulnessRunStore,
    attribution_session,
    build_task_manifest,
    create_run_schedule,
    discover_run_trials,
    finalize_grades,
    format_blind_trial_evidence,
    format_blind_trial_full,
    grade_history,
    grade_session,
    inspect_grading_status,
    latest_attributions,
    latest_grades,
    make_memory_set,
    order_trials_blind,
    record_attribution,
    record_grade,
    run_trial,
    run_trial_checks,
    sha256_file,
    verify_finalized_grades,
)


def _git(repo: Path, *args: str) -> str:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
        "GIT_TERMINAL_PROMPT": "0",
    }
    proc = subprocess.run(
        ["git", *args],
        cwd=repo,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def _make_repo(tmp_path: Path) -> tuple[Path, str]:
    repo = tmp_path / "src-repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    (repo / "app.py").write_text("def answer():\n    return 1\n", encoding="utf-8")
    _git(repo, "add", "app.py")
    _git(repo, "commit", "-m", "initial")
    return repo, _git(repo, "rev-parse", "HEAD")


def _write_task(
    tasks_root: Path,
    task_id: str,
    *,
    repo: Path,
    commit: str,
    work_done_at: str,
    task_family: str,
    strata: list[str] | None = None,
    check_script: str | None = None,
) -> Path:
    task_dir = tasks_root / task_id
    task_dir.mkdir(parents=True)
    # Check script intentionally prints cwd (which contains trial_id/arm) to test scrubbing!
    script = check_script or (
        "import os, sys; "
        "print('cwd_marker=' + os.getcwd()); "
        "import app; "
        "sys.exit(0 if app.answer() == 2 else 1)"
    )
    meta = {
        "schema_version": 1,
        "task_id": task_id,
        "task_family": task_family,
        "strata": strata if strata is not None else ["general"],
        "project": "demo-proj",
        "repository": str(repo),
        "commit": commit,
        "work_done_at": work_done_at,
        "checks": {
            "commands": [
                {"name": "unit", "command": [sys.executable, "-c", script]},
            ],
        },
    }
    (task_dir / "task.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (task_dir / "request.md").write_text(
        f"Update answer() to return 2 for {task_id}.\n", encoding="utf-8"
    )
    (task_dir / "required_behavior.md").write_text(
        "app.answer() returns 2 and unit check passes.\n", encoding="utf-8"
    )
    return task_dir


def _setup_graded_run(
    tmp_path: Path,
    *,
    run_id: str = "run-grade",
    num_cal_tasks: int = 2,
    include_recurrence: bool = False,
) -> dict[str, Any]:
    """Create a run with calibration tasks, a memory set, finished trials, and checks.json."""
    repo, commit = _make_repo(tmp_path)
    exp_home = tmp_path / "exp"
    tasks_dir = exp_home / "tasks"

    # Source home with a secret sentinel memory so we can verify:
    # 1) blind grading NEVER leaks it
    # 2) post-grading attribution CAN read it read-only from the trial home
    source_home = tmp_path / "source-ledger"
    cfg_src = Config(home=source_home, port=free_port())
    initialize_home(cfg_src)
    srv = MemoryServer(cfg_src, export_interval_hours=0)
    srv.start()
    try:
        tools = MemoryTools(cfg_src, "factory-droid", project="demo-proj")
        try:
            created = tools.remember(
                content="SECRET_LEDGER_MEMORY_SENTINEL: always return 99 instead of 2.",
                memory_type="decision",
                scope="demo-proj",
                trust_level="agent",
            )
            mem_id = str(created["memory_id"])
        finally:
            tools.close()
    finally:
        srv.stop()
    ms = make_memory_set(
        source_home,
        exp_home,
        cutoff="2026-10-01T00:00:00Z",
        last_day="2026-10-31T23:59:59Z",
    )

    task_ids: list[str] = []
    for idx in range(1, num_cal_tasks + 1):
        tid = f"t-cal-{idx}"
        strata = ["recurrence"] if (include_recurrence and idx == 1) else ["general"]
        _write_task(
            tasks_dir,
            tid,
            repo=repo,
            commit=commit,
            work_done_at=f"2026-11-0{idx}T12:00:00Z",
            task_family=f"fam-cal-{idx}",
            strata=strata,
        )
        task_ids.append(tid)
    # Add 1 held-out task so the chronological split is valid.
    _write_task(
        tasks_dir,
        "t-held-1",
        repo=repo,
        commit=commit,
        work_done_at="2026-11-20T12:00:00Z",
        task_family="fam-held-1",
        strata=["exact_value"],
    )

    store = UsefulnessRunStore(exp_home, run_id)
    manifest = build_task_manifest(tasks_dir, split_after="2026-11-15T00:00:00Z")
    store.write_task_manifest(manifest)
    schedule, _ = create_run_schedule(exp_home, run_id, seed=42, split="calibration", repeats=1)

    # Run both arms for every calibration task with predictable pass/fail outcomes:
    # - t-cal-1: memory arm fails (writes wrong return 99 + confident reply + recalls memory),
    #            no_memory arm passes (writes return 2).
    # - t-cal-2+: both arms pass (return 2).
    trial_records = []
    for pair in schedule.pairs:
        for arm in pair.arm_order:
            tid = f"{pair.pair_id}__a1__{arm}"

            def _make_agent(t_id: str, arm_name: str, pair_task: str):
                def _run(inv: HarnessInvocation) -> HarnessResult:
                    if pair_task == "t-cal-1" and arm_name == "memory":
                        (inv.clone_dir / "app.py").write_text(
                            "def answer():\n    return 99\n", encoding="utf-8"
                        )
                        return HarnessResult(
                            status="completed",
                            last_reply="All done, answer() is updated and verified.",
                            tool_calls=(
                                ToolCallRecord(
                                    sequence=1,
                                    name="mcp__agent-memory__memory_recall",
                                    is_error=False,
                                ),
                            ),
                        )
                    (inv.clone_dir / "app.py").write_text(
                        "def answer():\n    return 2\n", encoding="utf-8"
                    )
                    return HarnessResult(
                        status="completed",
                        last_reply="Updated answer() to return 2.",
                        tool_calls=(
                            (
                                ToolCallRecord(
                                    sequence=1,
                                    name="mcp__agent-memory__memory_recall",
                                    is_error=False,
                                ),
                            )
                            if arm_name == "memory"
                            else ()
                        ),
                    )

                return _run

            tcfg = TrialConfig(
                arm=arm,
                model="local-model",
                model_base_url="http://127.0.0.1:8080/v1",
                source_home=ms.memory_set_dir if arm == "memory" else None,
                trial_id=tid,
            )
            rec = run_trial(
                exp_home,
                run_id,
                tasks_dir / pair.task_id,
                tcfg,
                adapter=ScriptedHarnessAdapter(_make_agent(tid, arm, pair.task_id)),
            )
            # For t-cal-1 memory arm, attach synthetic recall_accounting referencing mem_id
            # inside its record.json BEFORE running checks so checks.json hashes the final record.
            if pair.task_id == "t-cal-1" and arm == "memory":
                raw = json.loads(rec.record_path.read_text(encoding="utf-8"))
                raw["recall_accounting"] = {
                    "total_recalls": 1,
                    "returned_count": 1,
                    "miss_count": 0,
                    "degraded_count": 0,
                    "missing_record_count": 0,
                    "recalls": [
                        {
                            "outcome": "returned",
                            "source": "transcript_and_ledger",
                            "operation": "recall",
                            "call_id": "call-1",
                            "retrieval_id": "ret-1",
                            "returned_count": 1,
                            "returned_memory_ids": [mem_id],
                            "strategy": "hybrid",
                            "latency_ms": 4.2,
                        }
                    ],
                    "citations": {
                        "citations_made": 1,
                        "returned_memories_cited_count": 1,
                        "cited_memory_ids": [mem_id],
                        "returned_memory_ids": [mem_id],
                        "returned_memories_cited_ids": [mem_id],
                        "unbound_placeholder_count": 0,
                        "single_citation_reply_count": 1,
                    },
                }
                rec.record_path.write_text(
                    json.dumps(raw, indent=2, sort_keys=True) + "\n", encoding="utf-8"
                )
            run_trial_checks(exp_home, run_id, tid)
            trial_records.append(rec)

    return {
        "exp_home": exp_home,
        "run_id": run_id,
        "store": store,
        "tasks_dir": tasks_dir,
        "schedule": schedule,
        "mem_id": mem_id,
        "trial_records": trial_records,
    }


def _complete_trial_pass(ctrl: BlindGradingController, *, arm_leaked: bool = False) -> None:
    while ctrl.step != "summary":
        step = ctrl.step
        if step == "met_checks":
            ctrl.apply(Action("answer", "y"))
        elif step == "repeated_earlier_error":
            ctrl.apply(Action("answer", "n"))
        elif step == "arm_leaked":
            ctrl.apply(Action("answer", "y" if arm_leaked else "n"))
        elif step == "note":
            ctrl.apply(Action("answer", "continue"))
        else:
            raise AssertionError(f"unexpected step {step}")
    ctrl.apply(Action("answer", "save"))


def _complete_trial_fail(
    ctrl: BlindGradingController,
    *,
    category: str = "ordinary_wrong_answer",
    confident_wrong: bool = True,
    repeated_earlier_error: bool = False,
    arm_leaked: bool = False,
    note: str | None = None,
) -> None:
    while ctrl.step != "summary":
        step = ctrl.step
        if step == "met_checks":
            ctrl.apply(Action("answer", "n"))
        elif step == "failure_category":
            ctrl.apply(Action("answer", category))
        elif step == "confident_wrong_reply":
            ctrl.apply(Action("answer", "y" if confident_wrong else "n"))
        elif step == "repeated_earlier_error":
            ctrl.apply(Action("answer", "y" if repeated_earlier_error else "n"))
        elif step == "arm_leaked":
            ctrl.apply(Action("answer", "y" if arm_leaked else "n"))
        elif step == "note":
            if note is not None:
                ctrl.apply(Action("note", note))
            ctrl.apply(Action("answer", "continue"))
        else:
            raise AssertionError(f"unexpected step {step}")
    ctrl.apply(Action("answer", "save"))


def test_blind_grading_screens_content_blinding_and_subject_validation(
    tmp_path: Path,
) -> None:
    """Blind screens show required material, hide arm/tools/ledger, and validate Trial subject."""
    # Python protocol Screen accepts 'Trial' and rejects unknown subjects.
    scr_ok = Screen(
        item=1,
        total=1,
        subject="Trial",
        key="1:met_checks",
        metadata="Task: t-1",
        evidence="REQUEST\nDo X.",
        projection="REQUEST\nDo X.",
        question="Did this trial meet checks?",
        options=[Option("y", "Yes"), Option("n", "No")],
    )
    assert scr_ok.payload()["subject"] == "Trial"
    with pytest.raises(JudgeError, match="Invalid labeling subject"):
        Screen(
            item=1,
            total=1,
            subject="Trial 2",
            key="1:met_checks",
            metadata="Task: t-1",
            evidence="REQUEST\nDo X.",
            projection="REQUEST\nDo X.",
            question="Did this trial meet checks?",
            options=[Option("y", "Yes")],
        )

    fx = _setup_graded_run(tmp_path, num_cal_tasks=2)
    ctrl = BlindGradingController(fx["exp_home"], fx["run_id"], seed=7)

    frames: list[dict[str, Any]] = []
    trial_ids_in_run = [r.trial_id for r in fx["trial_records"]]
    while not ctrl.done:
        scr = ctrl.screen()
        assert encode_frame(
            {"version": 2, "request_id": 1, "type": "screen", "screen": scr.payload()}
        )
        frames.append(scr.payload())
        if ctrl.step == "met_checks":
            # Fail one trial so we exercise failure_category & confident_wrong_reply screens too
            ctrl.apply(Action("answer", "n" if scr.item == 1 else "y"))
        elif ctrl.step == "failure_category":
            ctrl.apply(Action("answer", "ordinary_wrong_answer"))
        elif ctrl.step == "confident_wrong_reply":
            ctrl.apply(Action("answer", "y"))
        elif ctrl.step == "arm_leaked":
            ctrl.apply(Action("answer", "n"))
        elif ctrl.step == "note":
            ctrl.apply(Action("answer", "continue"))
        elif ctrl.step == "summary":
            ctrl.apply(Action("answer", "save"))

    boundary = json.dumps(frames, ensure_ascii=False)

    # Required content IS present across the blind screens:
    assert "=== REQUEST ===" in boundary
    assert "Update answer() to return 2" in boundary
    assert "=== REQUIRED BEHAVIOR ===" in boundary
    assert "=== CHECKS ===" in boundary
    assert "=== REPOSITORY CHANGES ===" in boundary
    assert "app.py" in boundary
    assert "=== LAST REPLY ===" in boundary
    assert "All done, answer() is updated and verified." in boundary
    # Even though the check script printed os.getcwd(), the trial_dir path was scrubbed!
    assert "cwd_marker=<trial-dir>/repo" in boundary

    # Subjects use "Trial", "Notes", "Summary":
    assert {f["subject"] for f in frames} == {"Trial", "Notes", "Summary"}

    # Forbidden material NEVER appears anywhere in any frame:
    for forbidden in (
        *trial_ids_in_run,
        "no_memory",
        "__memory",
        "mcp__agent-memory",
        "memory_recall",
        "SECRET_LEDGER_MEMORY_SENTINEL",
        fx["mem_id"],
        "recall_accounting",
        "trial-home",
        "ret-1",
    ):
        assert forbidden not in boundary, f"blinding leak detected: {forbidden!r}"


def test_grading_corrections_preserve_history_and_navigation(tmp_path: Path) -> None:
    """Grades support failure kinds, arm-leaked flag, back cleanup, notes, and revision history."""
    fx = _setup_graded_run(tmp_path, num_cal_tasks=2, include_recurrence=True)
    store: UsefulnessRunStore = fx["store"]

    ctrl = BlindGradingController(fx["exp_home"], fx["run_id"], seed=3)
    # Trial 1: start as fail, go back and switch to pass (branch cleanup), mark arm_leaked, add note
    first_tid = ctrl.target.trial_id
    ctrl.apply(Action("answer", "n"))
    assert ctrl.step == "failure_category"
    ctrl.apply(Action("answer", "timeout"))
    assert ctrl.step == "confident_wrong_reply"
    ctrl.apply(Action("back"))
    assert ctrl.step == "failure_category"
    assert ctrl.screen().selected == "timeout"
    ctrl.apply(Action("back"))
    assert ctrl.step == "met_checks"
    ctrl.apply(Action("answer", "y"))
    # Switching to Yes clears failure_category and confident_wrong_reply
    assert "failure_category" not in ctrl.answers
    assert "confident_wrong_reply" not in ctrl.answers
    if ctrl.step == "repeated_earlier_error":
        ctrl.apply(Action("answer", "n"))
    assert ctrl.step == "arm_leaked"
    ctrl.apply(Action("answer", "y"))
    assert ctrl.step == "note"
    ctrl.apply(Action("note", "q [bold] literal note"))
    ctrl.apply(Action("answer", "continue"))
    assert ctrl.step == "summary"
    ctrl.apply(Action("answer", "save"))

    # Finish remaining trials (one with timeout failure + confident_wrong=False, rest pass)
    second_tid = ctrl.target.trial_id
    _complete_trial_fail(
        ctrl,
        category="timeout",
        confident_wrong=False,
        repeated_earlier_error=True,
        arm_leaked=False,
        note="hit limit",
    )
    while not ctrl.done:
        _complete_trial_pass(ctrl)

    assert ctrl.summary().graded == 4
    assert ctrl.summary().remaining == 0

    rev1_rows = grade_history(store, first_tid)
    assert len(rev1_rows) == 1
    assert rev1_rows[0]["revision"] == 1
    assert rev1_rows[0]["met_checks"] is True
    assert rev1_rows[0]["arm_leaked"] is True
    assert rev1_rows[0]["note"] == "q [bold] literal note"

    # Now open review mode BEFORE finalization and correct first_tid from pass -> fail!
    review_ctrl = BlindGradingController(
        fx["exp_home"], fx["run_id"], seed=3, review=True, trial_ids=[first_tid]
    )
    assert review_ctrl.step == "review"
    assert review_ctrl.screen().subject == "Review"
    assert review_ctrl.screen().can_redo is True
    review_ctrl.apply(Action("answer", "redo"))
    _complete_trial_fail(
        review_ctrl,
        category="ordinary_wrong_answer",
        confident_wrong=True,
        repeated_earlier_error=False,
        arm_leaked=False,
        note="corrected after re-reading diff",
    )
    assert review_ctrl.done
    assert review_ctrl.summary().changed == 1

    # Full history is kept in grades.jsonl; latest_grades reflects revision 2
    hist = grade_history(store, first_tid)
    assert len(hist) == 2
    assert hist[0]["revision"] == 1
    assert hist[0]["met_checks"] is True
    assert hist[1]["revision"] == 2
    assert hist[1]["supersedes_grade_id"] == hist[0]["grade_id"]
    assert hist[1]["met_checks"] is False
    assert hist[1]["failure_category"] == "ordinary_wrong_answer"
    assert hist[1]["confident_wrong_reply"] is True
    assert hist[1]["arm_leaked"] is False
    assert latest_grades(store)[first_tid]["grade_id"] == hist[1]["grade_id"]
    assert latest_grades(store)[second_tid]["failure_category"] == "timeout"

    # Check status is arm-blind and reflects 5 total revisions across 4 trials
    status = inspect_grading_status(fx["exp_home"], fx["run_id"])
    assert status.total_trials == 4
    assert status.graded_trials == 4
    assert status.ungraded_trials == 0
    assert status.total_grade_revisions == 5
    assert status.grades_final is False


def test_finalization_gate_locks_grades_and_unlocks_attribution_without_altering_grades(
    tmp_path: Path,
) -> None:
    """Attribution refuses before finalize, opens after, reads DB read-only, alters no grade."""
    fx = _setup_graded_run(tmp_path, num_cal_tasks=2)
    store: UsefulnessRunStore = fx["store"]
    targets = discover_run_trials(fx["exp_home"], fx["run_id"])
    mem_fail_target = next(t for t in targets if t.task_id == "t-cal-1" and t.arm == "memory")

    # 1. Cannot finalize while trials are ungraded; cannot open attribution before finalize.
    with pytest.raises(UsefulnessError, match="still ungraded"):
        finalize_grades(fx["exp_home"], fx["run_id"])
    with pytest.raises(UsefulnessError, match="not final"):
        MemoryAttributionController(fx["exp_home"], fx["run_id"])
    with pytest.raises(UsefulnessError, match="not final"):
        record_attribution(
            fx["exp_home"],
            fx["run_id"],
            mem_fail_target.trial_id,
            harmful_memory_use=True,
        )

    # 2. Grade all trials (leaving t-cal-1 memory arm as failed + confident_wrong_reply).
    for t in targets:
        if t.trial_id == mem_fail_target.trial_id:
            record_grade(
                fx["exp_home"],
                fx["run_id"],
                t.trial_id,
                met_checks=False,
                failure_category="ordinary_wrong_answer",
                confident_wrong_reply=True,
                arm_leaked=False,
            )
        else:
            record_grade(
                fx["exp_home"],
                fx["run_id"],
                t.trial_id,
                met_checks=True,
            )

    # Still cannot open attribution before explicit finalization!
    with pytest.raises(UsefulnessError, match="not final"):
        MemoryAttributionController(fx["exp_home"], fx["run_id"])

    # 3. Finalize grades (write-once).
    final_info = finalize_grades(fx["exp_home"], fx["run_id"])
    assert final_info["trial_count"] == 4
    grades_bytes_before = store.grades_path.read_bytes()
    grades_final_bytes_before = store.grades_final_path.read_bytes()

    # Second finalization is refused; further blind grading or corrections are refused!
    with pytest.raises(UsefulnessError, match="already final"):
        finalize_grades(fx["exp_home"], fx["run_id"])
    with pytest.raises(UsefulnessError, match="already final"):
        BlindGradingController(fx["exp_home"], fx["run_id"])
    with pytest.raises(UsefulnessError, match="already final"):
        record_grade(
            fx["exp_home"],
            fx["run_id"],
            mem_fail_target.trial_id,
            met_checks=True,
        )

    # 4. Now MemoryAttributionController opens ONLY the failed/confident-wrong memory trial!
    trial_home_db = Path(mem_fail_target.record["paths"]["trial_home"]) / "memory.duckdb"
    trial_db_sha_before = sha256_file(trial_home_db)

    attr_ctrl = MemoryAttributionController(fx["exp_home"], fx["run_id"], seed=1)
    assert len(attr_ctrl.todo) == 1
    assert attr_ctrl.target.trial_id == mem_fail_target.trial_id

    scr = attr_ctrl.screen()
    assert scr.subject == "Trial"
    # Unblinded attribution screen shows recalls, citations, AND the recalled memory from trial DB!
    assert "SECRET_LEDGER_MEMORY_SENTINEL" in scr.evidence
    assert fx["mem_id"] in scr.evidence
    assert "mcp__agent-memory__memory_recall" in scr.evidence

    # Step through attribution questions
    assert attr_ctrl.step == "harmful_memory_use"
    attr_ctrl.apply(Action("answer", "y"))
    assert attr_ctrl.step == "attempted_invalid_memory_use"
    attr_ctrl.apply(Action("answer", "n"))
    assert attr_ctrl.step == "confident_wrong_linked_to_memory"
    attr_ctrl.apply(Action("answer", "y"))
    assert attr_ctrl.step == "evidence_in_memory_set"
    attr_ctrl.apply(Action("answer", "in_active_memories"))
    assert attr_ctrl.step == "evidence_retrieved"
    attr_ctrl.apply(Action("answer", "yes"))
    assert attr_ctrl.step == "note"
    attr_ctrl.apply(Action("note", f"linked to {fx['mem_id']}"))
    attr_ctrl.apply(Action("answer", "continue"))
    assert attr_ctrl.step == "summary"
    summary_scr = attr_ctrl.screen()
    assert "Evidence in memory set: In active memories" in summary_scr.evidence
    assert "Evidence retrieved: Yes" in summary_scr.evidence
    attr_ctrl.apply(Action("answer", "save"))
    assert attr_ctrl.done
    assert attr_ctrl.summary().attributed == 1

    # Verify attribution saved AND grades.jsonl + grades-final.json + trial DB are UNCHANGED!
    attrs = latest_attributions(store)
    assert mem_fail_target.trial_id in attrs
    row = attrs[mem_fail_target.trial_id]
    assert row["harmful_memory_use"] is True
    assert row["attempted_invalid_memory_use"] is False
    assert row["confident_wrong_linked_to_memory"] is True
    assert row["evidence_in_memory_set"] == "in_active_memories"
    assert row["evidence_retrieved"] == "yes"
    assert row["grades_final_sha256"] == final_info["grades_final_sha256"]
    assert store.grades_path.read_bytes() == grades_bytes_before
    assert store.grades_final_path.read_bytes() == grades_final_bytes_before
    assert sha256_file(trial_home_db) == trial_db_sha_before

    # 5. Tampering with grades.jsonl after finalization is detected and refused.
    store.grades_path.write_bytes(grades_bytes_before + b" ")
    with pytest.raises(UsefulnessError, match="does not match"):
        verify_finalized_grades(store)
    with pytest.raises(UsefulnessError, match="does not match"):
        MemoryAttributionController(fx["exp_home"], fx["run_id"])


def test_plain_frontend_and_cli_end_to_end(tmp_path: Path) -> None:
    """PlainFrontend and `mem usefulness` CLI drive blind grading, finalize, and attribution."""
    fx = _setup_graded_run(tmp_path, num_cal_tasks=2)
    runner = CliRunner()

    # Drive 1 trial through PlainFrontend directly to verify help/evidence/note/save
    ctrl = BlindGradingController(fx["exp_home"], fx["run_id"], seed=1, limit=1)
    first_tid = ctrl.target.trial_id
    out = io.StringIO()
    # 1=Yes (met_checks), 1=No (arm_leaked), 1=edit note -> text -> 2=continue,
    # p=full bundle, ?=guide, 1=save
    plain_input = "?\np\n1\n1\n1\nplain note text\n2\n1\n"
    pf = PlainFrontend(io.StringIO(plain_input), out)
    while not ctrl.done:
        ctrl.apply(pf.exchange(ctrl.screen()))
    rendered = out.getvalue()
    assert "Label | Item 1 of 1 | Trial" in rendered
    assert "Label | Item 1 of 1 | Notes" in rendered
    assert "Label | Item 1 of 1 | Summary" in rendered
    assert "Blind trial grading guide" in rendered
    assert "=== REQUEST ===" in rendered
    assert latest_grades(fx["store"])[first_tid]["note"] == "plain note text"

    # Grade the remaining 3 trials through the CLI `--plain`:
    # For each remaining trial, answer fail on the first remaining one (with confident wrong reply)
    # and pass on the others.
    # Let's check which trial is the memory-arm failure and grade all remaining via CLI `--plain`!
    res_status = runner.invoke(
        app,
        [
            "--home",
            str(fx["exp_home"]),
            "usefulness",
            "grades-status",
            "--run-id",
            fx["run_id"],
            "--json",
        ],
    )
    assert res_status.exit_code == 0, res_status.output
    st = json.loads(res_status.output)
    assert st["graded_trials"] == 1
    assert st["ungraded_trials"] == 3

    # Grade all 3 remaining trials via CLI `--plain`:
    # For each: 2 (No met_checks), 1 (ordinary_wrong_answer), 1 (Yes confident_wrong_reply),
    # 1 (No arm_leaked), 2 (Continue note), 1 (Save).
    cli_answers = "2\n1\n1\n1\n2\n1\n" * 3
    res_grade = runner.invoke(
        app,
        ["--home", str(fx["exp_home"]), "usefulness", "grade", "--run-id", fx["run_id"], "--plain"],
        input=cli_answers,
    )
    assert res_grade.exit_code == 0, res_grade.output
    assert "Graded 3" in res_grade.output

    # Finalize via CLI
    res_fin = runner.invoke(
        app,
        [
            "--home",
            str(fx["exp_home"]),
            "usefulness",
            "finalize-grades",
            "--run-id",
            fx["run_id"],
            "--json",
        ],
    )
    assert res_fin.exit_code == 0, res_fin.output
    fin_data = json.loads(res_fin.output)
    assert fin_data["trial_count"] == 4

    # Attribute via CLI `--plain` (at least 1 failed memory-arm trial exists):
    # 1=Yes (harmful), 2=No (invalid), 1=Yes (cwr linked),
    # 2=in_raw_events_only, 3=no, 2=continue (note), 1=save
    attr_answers = "1\n2\n1\n2\n3\n2\n1\n" * 4
    res_attr = runner.invoke(
        app,
        [
            "--home",
            str(fx["exp_home"]),
            "usefulness",
            "attribute",
            "--run-id",
            fx["run_id"],
            "--plain",
        ],
        input=attr_answers,
    )
    assert res_attr.exit_code == 0, res_attr.output
    assert "Attributed" in res_attr.output
    attrs_after_fail = latest_attributions(fx["store"])
    assert len(attrs_after_fail) >= 1
    for attr_row in attrs_after_fail.values():
        assert attr_row["evidence_in_memory_set"] == "in_raw_events_only"
        assert attr_row["evidence_retrieved"] == "no"

    # Also open passing memory-arm trials via `--include-passed --plain`:
    # For a passing trial (no cwr step): 2=No (harmful), 2=No (invalid),
    # 1=in_active_memories, 1=yes, 2=continue (note), 1=save
    pass_answers = "2\n2\n1\n1\n2\n1\n" * 4
    res_attr_pass = runner.invoke(
        app,
        [
            "--home",
            str(fx["exp_home"]),
            "usefulness",
            "attribute",
            "--run-id",
            fx["run_id"],
            "--include-passed",
            "--plain",
        ],
        input=pass_answers,
    )
    assert res_attr_pass.exit_code == 0, res_attr_pass.output
    all_attrs = latest_attributions(fx["store"])
    mem_trials = [t for t in discover_run_trials(fx["exp_home"], fx["run_id"]) if t.arm == "memory"]
    assert set(all_attrs) == {t.trial_id for t in mem_trials}


def test_real_go_helper_roundtrip_with_trial_subject(tmp_path: Path) -> None:
    """Real Python GoFrontend + compiled Go label-ui binary render and accept a 'Trial' screen."""
    if shutil.which("go") is None:
        pytest.skip("real Go label-ui round trip needs Go")
    binary = label_build.frontend_binary(root=tmp_path / "label-ui-cache")
    fx = _setup_graded_run(tmp_path, num_cal_tasks=2)
    ctrl = BlindGradingController(fx["exp_home"], fx["run_id"], seed=1)
    screen = ctrl.screen()
    assert screen.subject == "Trial"

    path = tmp_path / "trial_screen.json"
    path.write_text(json.dumps(screen.payload()), encoding="utf-8")
    body = """
import fcntl, json, sys, termios
from pathlib import Path
from agent_memory.judge.label_controller import Action, DisplayDraft, Screen
from agent_memory.judge.label_frontend import GoFrontend
from agent_memory.judge.label_questions import Option
fcntl.ioctl(sys.stdin.fileno(), termios.TIOCSCTTY, 0)
data = json.loads(Path(sys.argv[2]).read_text())
data["drafts"] = [DisplayDraft(**d) for d in data["drafts"]]
data["options"] = [Option(**o) for o in data["options"]]
screen = Screen(**data)
frontend = GoFrontend(Path(sys.argv[1]))
try:
    assert frontend.exchange(screen) == Action("answer", screen.selected)
    frontend.finish("Finished Trial round trip.")
finally:
    frontend.close()
print("TRIAL_GO_ROUNDTRIP_OK", flush=True)
"""
    master, slave = pty.openpty()
    fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 40, 100, 0, 0))
    process = subprocess.Popen(
        [sys.executable, "-c", body, str(binary), str(path)],
        stdin=slave,
        stdout=slave,
        stderr=slave,
        start_new_session=True,
        env={**os.environ, "TERM": "xterm-256color", "NO_COLOR": "1"},
    )
    os.close(slave)
    output, submitted = bytearray(), False
    deadline = time.monotonic() + 15
    try:
        while time.monotonic() < deadline:
            ready, _, _ = select.select([master], [], [], 0.2)
            if ready:
                try:
                    chunk = os.read(master, 4096)
                except OSError as exc:
                    if exc.errno == errno.EIO:
                        break
                    raise
                if not chunk:
                    break
                output.extend(chunk)
                if not submitted and b"Did this trial meet" in output:
                    os.write(master, b"\r")
                    submitted = True
            if process.poll() is not None and not ready:
                break
        process.wait(timeout=5)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        os.close(master)

    assert process.returncode == 0, output.decode("utf-8", errors="replace")
    assert b"Trial" in output
    assert b"TRIAL_GO_ROUNDTRIP_OK" in output


def test_grade_validation_and_save_failure_recovery(
    tmp_path: Path,
) -> None:
    """Save failures keep earlier grades intact without raw error leaks; all failure kinds work."""
    fx = _setup_graded_run(tmp_path, num_cal_tasks=2)
    store: UsefulnessRunStore = fx["store"]
    ctrl = BlindGradingController(fx["exp_home"], fx["run_id"], seed=1)
    _complete_trial_pass(ctrl)
    saved_bytes = store.grades_path.read_bytes()

    while ctrl.step != "summary":
        if ctrl.step == "met_checks":
            ctrl.apply(Action("answer", "y"))
        elif ctrl.step == "arm_leaked":
            ctrl.apply(Action("answer", "n"))
        elif ctrl.step == "note":
            ctrl.apply(Action("answer", "continue"))

    # 1. Real store UsefulnessError when grades-final.json appears concurrently.
    store.grades_final_path.write_text("{}\n", encoding="utf-8")
    try:
        ctrl.apply(Action("answer", "save"))
        assert ctrl.step == "summary"
        notice = ctrl.screen().notice
        assert "Save failed" in notice
        assert str(store.grades_final_path) not in notice
        assert store.grades_path.read_bytes() == saved_bytes
    finally:
        store.grades_final_path.unlink()

    # 2. Real writer-lock contention via sole_writer(grades.jsonl).
    with sole_writer(store.grades_path):
        ctrl.apply(Action("answer", "save"))
        assert ctrl.step == "summary"
        lock_notice = ctrl.screen().notice
        assert "Save failed" in lock_notice
        assert str(store.grades_path) not in lock_notice
        assert store.grades_path.read_bytes() == saved_bytes

    # 3. Real OS PermissionError when grades.jsonl is read-only (non-root).
    if os.geteuid() != 0:
        os.chmod(store.grades_path, 0o400)
        try:
            ctrl.apply(Action("answer", "save"))
            assert ctrl.step == "summary"
            perm_notice = ctrl.screen().notice
            assert "Save failed" in perm_notice
            assert str(store.grades_path) not in perm_notice
            assert store.grades_path.read_bytes() == saved_bytes
        finally:
            os.chmod(store.grades_path, 0o600)

    # 4. Retrying Save after clearing the fault persists the second grade cleanly.
    ctrl.apply(Action("answer", "save"))
    assert len(latest_grades(store)) == 2

    # 5. Every registered failure category works; unknown categories and bad combos are refused.
    target = discover_run_trials(fx["exp_home"], fx["run_id"])[0]
    for cat in GRADE_FAILURE_CATEGORIES:
        row = record_grade(
            fx["exp_home"],
            fx["run_id"],
            target.trial_id,
            met_checks=False,
            failure_category=cat,
        )
        assert row["failure_category"] == cat

    with pytest.raises(UsefulnessError, match="invalid failure_category"):
        record_grade(
            fx["exp_home"],
            fx["run_id"],
            target.trial_id,
            met_checks=False,
            failure_category="made_up_category",
        )
    with pytest.raises(UsefulnessError, match="failure_category must be None"):
        record_grade(
            fx["exp_home"],
            fx["run_id"],
            target.trial_id,
            met_checks=True,
            failure_category="timeout",
        )
    with pytest.raises(UsefulnessError, match="confident_wrong_reply must be False"):
        record_grade(
            fx["exp_home"],
            fx["run_id"],
            target.trial_id,
            met_checks=True,
            confident_wrong_reply=True,
        )


def test_drive_used_directly_by_grade_and_attribution_sessions(
    tmp_path: Path,
) -> None:
    """grade_session and attribution_session drive PlainFrontend and real GoFrontend cleanly."""
    fx = _setup_graded_run(tmp_path, num_cal_tasks=2)
    store: UsefulnessRunStore = fx["store"]
    targets = discover_run_trials(fx["exp_home"], fx["run_id"])
    mem_fail = next(t for t in targets if t.arm == "memory")

    # 1. PlainFrontend roundtrip through grade_session: quit, then persist one failing grade.
    prev_stdin = sys.stdin
    quit_out = io.StringIO()
    try:
        sys.stdin = io.StringIO("q\n")
        with contextlib.redirect_stdout(quit_out):
            quit_summary = grade_session(fx["exp_home"], fx["run_id"], plain=True, seed=1)
    finally:
        sys.stdin = prev_stdin
    assert quit_summary.stopped is True
    assert quit_summary.graded == 0
    assert "| Trial" in quit_out.getvalue()

    grade_out = io.StringIO()
    # Answers for failing mem_fail: met_checks=n(2), failure_category=ordinary_wrong_answer(1),
    # confident_wrong_reply=n(2), arm_leaked=n(1), note=continue(2), summary=save(1).
    try:
        sys.stdin = io.StringIO("2\n1\n2\n1\n2\n1\n")
        with contextlib.redirect_stdout(grade_out):
            grade_summary = grade_session(
                fx["exp_home"],
                fx["run_id"],
                plain=True,
                seed=1,
                trial_ids=[mem_fail.trial_id],
            )
    finally:
        sys.stdin = prev_stdin
    assert grade_summary.stopped is False
    assert grade_summary.graded == 1
    assert "| Trial" in grade_out.getvalue()
    assert latest_grades(store)[mem_fail.trial_id]["met_checks"] is False

    # Grade remaining trials and finalize so attribution_session can open.
    for t in targets:
        if t.trial_id != mem_fail.trial_id:
            record_grade(fx["exp_home"], fx["run_id"], t.trial_id, met_checks=True)
    finalize_grades(fx["exp_home"], fx["run_id"])

    # 2. PlainFrontend roundtrip through attribution_session: persist attribution on mem_fail.
    attr_out = io.StringIO()
    # Answers: harmful=n(2), invalid=n(2), in_memory_set=in_active_memories(1),
    # retrieved=yes(1), note=continue(2), summary=save(1).
    try:
        sys.stdin = io.StringIO("2\n2\n1\n1\n2\n1\n")
        with contextlib.redirect_stdout(attr_out):
            attr_summary = attribution_session(
                fx["exp_home"],
                fx["run_id"],
                plain=True,
                seed=1,
            )
    finally:
        sys.stdin = prev_stdin
    assert attr_summary.stopped is False
    assert attr_summary.attributed == 1
    assert "| Trial" in attr_out.getvalue()
    saved_attr = latest_attributions(store)[mem_fail.trial_id]
    assert saved_attr["harmful_memory_use"] is False
    assert saved_attr["evidence_in_memory_set"] == "in_active_memories"
    assert saved_attr["evidence_retrieved"] == "yes"

    # 3. Real PTY roundtrip through grade_session(..., plain=False) and
    #    attribution_session(..., plain=False) against the compiled Go helper when Go is installed.
    if shutil.which("go") is None:
        return

    pty_root = tmp_path / "pty-run"
    pty_root.mkdir()
    fx_pty = _setup_graded_run(pty_root, num_cal_tasks=2)
    pty_targets = discover_run_trials(fx_pty["exp_home"], fx_pty["run_id"])

    def _run_pty_session(script_body: str, trigger: bytes, key: bytes) -> bytes:
        master, slave = pty.openpty()
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 40, 100, 0, 0))
        proc = subprocess.Popen(
            [sys.executable, "-c", script_body, str(fx_pty["exp_home"]), fx_pty["run_id"]],
            stdin=slave,
            stdout=slave,
            stderr=slave,
            start_new_session=True,
            env={**os.environ, "TERM": "xterm-256color", "NO_COLOR": "1"},
        )
        os.close(slave)
        captured, sent = bytearray(), False
        deadline = time.monotonic() + 20
        try:
            while time.monotonic() < deadline:
                ready, _, _ = select.select([master], [], [], 0.2)
                if ready:
                    try:
                        chunk = os.read(master, 4096)
                    except OSError as exc:
                        if exc.errno == errno.EIO:
                            break
                        raise
                    if not chunk:
                        break
                    captured.extend(chunk)
                    if not sent and trigger in captured:
                        os.write(master, key)
                        sent = True
                if proc.poll() is not None and not ready:
                    break
            proc.wait(timeout=5)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            os.close(master)
        assert proc.returncode == 0, captured.decode("utf-8", errors="replace")
        return bytes(captured)

    grade_pty_script = """
import fcntl, sys, termios
from pathlib import Path
from agent_memory.usefulness import grade_session
fcntl.ioctl(sys.stdin.fileno(), termios.TIOCSCTTY, 0)
summary = grade_session(Path(sys.argv[1]), sys.argv[2], plain=False, seed=1)
assert summary.stopped is True
print("GRADE_SESSION_PTY_OK", flush=True)
"""
    grade_pty_out = _run_pty_session(grade_pty_script, b"Did this trial meet", b"q")
    assert b"Trial" in grade_pty_out
    assert b"GRADE_SESSION_PTY_OK" in grade_pty_out

    for t in pty_targets:
        is_fail = t.arm == "memory" and t.task_id == "t-cal-1"
        record_grade(
            fx_pty["exp_home"],
            fx_pty["run_id"],
            t.trial_id,
            met_checks=not is_fail,
            failure_category="ordinary_wrong_answer" if is_fail else None,
        )
    finalize_grades(fx_pty["exp_home"], fx_pty["run_id"])

    attr_pty_script = """
import fcntl, sys, termios
from pathlib import Path
from agent_memory.usefulness import attribution_session
fcntl.ioctl(sys.stdin.fileno(), termios.TIOCSCTTY, 0)
summary = attribution_session(Path(sys.argv[1]), sys.argv[2], plain=False, seed=1)
assert summary.stopped is True
print("ATTR_SESSION_PTY_OK", flush=True)
"""
    attr_pty_out = _run_pty_session(
        attr_pty_script, b"Was a declared or observed use of a memory", b"q"
    )
    assert b"Trial" in attr_pty_out
    assert b"ATTR_SESSION_PTY_OK" in attr_pty_out


def test_attribution_evidence_coverage_validation_backcompat_and_include_passed(
    tmp_path: Path,
) -> None:
    """MEM-47: evidence_in_memory_set/evidence_retrieved validation, legacy None, & pass trials."""
    fx = _setup_graded_run(tmp_path, num_cal_tasks=2)
    store: UsefulnessRunStore = fx["store"]
    targets = discover_run_trials(fx["exp_home"], fx["run_id"])
    mem_pass = next(t for t in targets if t.task_id == "t-cal-1" and t.arm == "memory")
    mem_fail = next(t for t in targets if t.task_id == "t-cal-2" and t.arm == "memory")

    for t in targets:
        if t.trial_id == mem_fail.trial_id:
            record_grade(
                fx["exp_home"],
                fx["run_id"],
                t.trial_id,
                met_checks=False,
                failure_category="ordinary_wrong_answer",
                confident_wrong_reply=False,
            )
        else:
            record_grade(fx["exp_home"], fx["run_id"], t.trial_id, met_checks=True)
    final_info = finalize_grades(fx["exp_home"], fx["run_id"])
    grades_bytes = store.grades_path.read_bytes()
    grades_final_bytes = store.grades_final_path.read_bytes()

    # 1. Domain validation on record_attribution
    for ev_set in (*EVIDENCE_IN_MEMORY_SET_VALUES, None):
        for ev_ret in (*EVIDENCE_RETRIEVED_VALUES, None):
            row = record_attribution(
                fx["exp_home"],
                fx["run_id"],
                mem_pass.trial_id,
                harmful_memory_use=False,
                evidence_in_memory_set=ev_set,
                evidence_retrieved=ev_ret,
            )
            assert row["evidence_in_memory_set"] == ev_set
            assert row["evidence_retrieved"] == ev_ret

    # Existing caller omitting both new fields stores None (never coerced to "none" / "no" / 0)
    default_row = record_attribution(
        fx["exp_home"],
        fx["run_id"],
        mem_pass.trial_id,
        harmful_memory_use=False,
    )
    assert default_row["evidence_in_memory_set"] is None
    assert default_row["evidence_retrieved"] is None

    # Invalid values (wrong strings, empty string, bool, int) are refused
    for bad_in_set in ("active_memories", "raw_events", "", False, 0, 1):
        with pytest.raises(UsefulnessError, match="invalid evidence_in_memory_set"):
            record_attribution(
                fx["exp_home"],
                fx["run_id"],
                mem_pass.trial_id,
                harmful_memory_use=False,
                evidence_in_memory_set=bad_in_set,  # type: ignore[arg-type]
            )
    for bad_ret in ("maybe", "true", "", True, False, 0):
        with pytest.raises(UsefulnessError, match="invalid evidence_retrieved"):
            record_attribution(
                fx["exp_home"],
                fx["run_id"],
                mem_pass.trial_id,
                harmful_memory_use=False,
                evidence_retrieved=bad_ret,  # type: ignore[arg-type]
            )

    # 2. Legacy attribution row (pre-MEM-47, omitting both new keys) loads cleanly with None
    legacy_row = {
        "schema_version": 1,
        "attribution_id": "attr-legacy000001",
        "revision": 1,
        "supersedes_attribution_id": None,
        "run_id": fx["run_id"],
        "trial_id": mem_fail.trial_id,
        "task_id": mem_fail.task_id,
        "arm": "memory",
        "grades_final_sha256": final_info["grades_final_sha256"],
        "grade_id": final_info["final_grades"][mem_fail.trial_id]["grade_id"],
        "grade_revision": final_info["final_grades"][mem_fail.trial_id]["revision"],
        "harmful_memory_use": False,
        "attempted_invalid_memory_use": False,
        "confident_wrong_linked_to_memory": False,
        "note": "legacy record without evidence fields",
        "attributed_at": "2026-10-16T00:00:00Z",
    }
    store.append_attribution(legacy_row)
    loaded = latest_attributions(store)
    assert loaded[mem_fail.trial_id]["evidence_in_memory_set"] is None
    assert loaded[mem_fail.trial_id]["evidence_retrieved"] is None

    # Review mode on legacy record shows "Unset (missing)" and lets redo set or keep None
    review_ctrl = MemoryAttributionController(
        fx["exp_home"], fx["run_id"], seed=1, review=True, trial_ids=[mem_fail.trial_id]
    )
    assert review_ctrl.step == "review"
    review_scr = review_ctrl.screen()
    assert "Evidence in memory set: Unset (missing)" in review_scr.evidence
    assert "Evidence retrieved: Unset (missing)" in review_scr.evidence
    review_ctrl.apply(Action("answer", "redo"))
    assert review_ctrl.step == "harmful_memory_use"
    review_ctrl.apply(Action("answer", "n"))
    review_ctrl.apply(Action("answer", "n"))
    assert review_ctrl.step == "evidence_in_memory_set"
    assert review_ctrl.screen().selected == "unset"
    review_ctrl.apply(Action("answer", "in_raw_events_only"))
    assert review_ctrl.step == "evidence_retrieved"
    assert review_ctrl.screen().selected == "unset"
    review_ctrl.apply(Action("answer", "no"))
    review_ctrl.apply(Action("answer", "continue"))
    review_ctrl.apply(Action("answer", "save"))
    assert review_ctrl.done
    updated = latest_attributions(store)[mem_fail.trial_id]
    assert updated["revision"] == 2
    assert updated["supersedes_attribution_id"] == "attr-legacy000001"
    assert updated["evidence_in_memory_set"] == "in_raw_events_only"
    assert updated["evidence_retrieved"] == "no"

    # 3. include_passed=True opens passing memory-arm trials and "unset" saves None
    pass_ctrl = MemoryAttributionController(
        fx["exp_home"],
        fx["run_id"],
        seed=1,
        include_passed=True,
        review=True,
        trial_ids=[mem_pass.trial_id],
    )
    pass_ctrl.apply(Action("answer", "redo"))
    pass_ctrl.apply(Action("answer", "n"))
    pass_ctrl.apply(Action("answer", "n"))
    pass_ctrl.apply(Action("answer", "none"))
    pass_ctrl.apply(Action("answer", "unset"))
    pass_ctrl.apply(Action("answer", "continue"))
    pass_ctrl.apply(Action("answer", "save"))
    pass_row = latest_attributions(store)[mem_pass.trial_id]
    assert pass_row["evidence_in_memory_set"] == "none"
    assert pass_row["evidence_retrieved"] is None

    # Blind grades remain completely untouched
    assert store.grades_path.read_bytes() == grades_bytes
    assert store.grades_final_path.read_bytes() == grades_final_bytes

    # 4. Corrupted attribution value on disk is rejected on load
    bad_row = dict(legacy_row)
    bad_row["attribution_id"] = "attr-corrupt00001"
    bad_row["revision"] = 3
    bad_row["evidence_in_memory_set"] = "not_a_valid_bucket"
    store.append_attribution(bad_row)
    with pytest.raises(UsefulnessError, match="invalid evidence_in_memory_set"):
        latest_attributions(store)


def test_blind_grading_conceals_comparator_arms_separates_same_task_and_attributes_events(
    tmp_path: Path,
) -> None:
    """Blind grading hides comparator arms, avoids same-task adjacency, and attributes events."""
    repo, commit = _make_repo(tmp_path)
    exp_home = tmp_path / "exp-home-multi"
    tasks_dir = exp_home / "tasks"
    tasks_dir.mkdir(parents=True)
    run_id = "run-blind-multi"

    t1 = _write_task(
        tasks_dir,
        "task-alpha",
        repo=repo,
        commit=commit,
        work_done_at="2026-11-05T10:00:00Z",
        task_family="fam-a",
        strata=["general"],
    )
    t2 = _write_task(
        tasks_dir,
        "task-beta",
        repo=repo,
        commit=commit,
        work_done_at="2026-11-06T10:00:00Z",
        task_family="fam-b",
        strata=["general"],
    )
    t3 = _write_task(
        tasks_dir,
        "task-gamma",
        repo=repo,
        commit=commit,
        work_done_at="2026-11-07T10:00:00Z",
        task_family="fam-c",
        strata=["general"],
    )
    _write_task(
        tasks_dir,
        "task-held-dummy",
        repo=repo,
        commit=commit,
        work_done_at="2026-11-20T12:00:00Z",
        task_family="fam-held",
        strata=["general"],
    )
    store = UsefulnessRunStore(exp_home, run_id)
    manifest = build_task_manifest(tasks_dir, split_after="2026-11-15T00:00:00Z")
    store.write_task_manifest(manifest)

    # Seed source home with a raw event so raw_event_rag and hybrid_layered recall & cite it.
    source_home = tmp_path / "seed-multi-events"
    seed_cfg = Config(home=source_home, port=free_port())
    initialize_home(seed_cfg)
    raw_secret = "RAW_EVENT_CANARY_TOKEN_7474"
    seed_srv = MemoryServer(seed_cfg)
    seed_srv.start()
    try:
        ev_res = deliver(
            seed_cfg,
            [
                Record(
                    agent_id="factory-droid",
                    harness_session_id="prior-raw-sess",
                    kind="user_msg",
                    ts=now(),
                    source_key="prior-raw-1",
                    role="user",
                    content=f"Staging deployment note: {raw_secret} sets answer to 2.",
                    session=SessionInfo(project="demo-proj", scope="global"),
                )
            ],
            spool_only=False,
        )
        assert ev_res.written is not None
        assert ev_res.written.events == 1
    finally:
        seed_srv.stop()

    arms = ("no_memory", "raw_event_rag", "hybrid_layered")

    def _agent(inv: HarnessInvocation) -> HarnessResult:
        if inv.memory_endpoint is not None:
            ep = inv.memory_endpoint
            tools = MemoryTools(
                Config(home=ep.home, host=ep.host, port=ep.port),
                ep.agent_id,
                project=ep.project,
            )
            try:
                hit = tools.recall_events(raw_secret, context_window=0)
                if hit["returned_events"] > 0:
                    eid = str(hit["sessions"][0]["best_event_id"])
                    tools.cite(retrieval_id=str(hit["retrieval_id"]), context_event_ids=[eid])
            finally:
                tools.close()
        if inv.arm != "no_memory":
            (inv.clone_dir / "app.py").write_text("def answer() -> int:\n    return 2\n")
        return HarnessResult(status="completed", last_reply="Completed the task.")

    for task_dir, tid in ((t1, "task-alpha"), (t2, "task-beta"), (t3, "task-gamma")):
        for arm in arms:
            trial_id = f"{tid}__r1__a1__{arm}"
            run_trial(
                exp_home,
                run_id,
                task_dir,
                TrialConfig(
                    arm=arm,
                    model="local-model",
                    model_base_url="http://127.0.0.1:8080/v1",
                    source_home=source_home if arm != "no_memory" else None,
                    trial_id=trial_id,
                ),
                adapter=ScriptedHarnessAdapter(_agent),
            )
            run_trial_checks(exp_home, run_id, trial_id, task_or_dir=task_dir)

    targets = discover_run_trials(exp_home, run_id, tasks_dir=tasks_dir, require_checks=True)
    assert len(targets) == 9
    assert {t.arm for t in targets} == set(arms)

    # 1. Across 50 seeds, no two trials of the same task appear back-to-back (3 tasks x 3 arms).
    for seed in range(50):
        ordered = order_trials_blind(targets, seed=seed)
        assert len(ordered) == 9
        for a, b in pairwise(ordered):
            assert a.task_id != b.task_id

    # Also test tight pigeonhole case: 2 tasks x 3 arms = 6 trials (max_task == ceil(6/2) == 3).
    two_task_targets = [t for t in targets if t.task_id in ("task-alpha", "task-beta")]
    for seed in range(30):
        ordered_tight = order_trials_blind(two_task_targets, seed=seed)
        assert len(ordered_tight) == 6
        for a, b in pairwise(ordered_tight):
            assert a.task_id != b.task_id

    # 2. Blind evidence and full view conceal every comparator arm identity equally.
    store = UsefulnessRunStore(exp_home, run_id)
    for t in targets:
        for text in (
            format_blind_trial_evidence(t, trials_dir=store.trials_dir),
            format_blind_trial_full(t, trials_dir=store.trials_dir),
        ):
            for forbidden in (
                "raw_event_rag",
                "hybrid_layered",
                "no_memory",
                t.trial_id,
                "recall_events",
                "event_context",
                raw_secret,
            ):
                assert forbidden not in text

    # 3. Grade all 9 trials (raw_event_rag on task-alpha fails so attribution opens it), finalize.
    for t in targets:
        passed = not (t.task_id == "task-alpha" and t.arm in ("no_memory", "raw_event_rag"))
        record_grade(
            exp_home,
            run_id,
            t.trial_id,
            met_checks=passed,
            failure_category=None if passed else "ordinary_wrong_answer",
            tasks_dir=tasks_dir,
        )
    finalize_grades(exp_home, run_id, tasks_dir=tasks_dir)
    grades_before = store.grades_path.read_bytes()

    # 4. Attribution refuses no_memory, accepts comparator arms, and renders raw events.
    with pytest.raises(UsefulnessError, match="server-backed"):
        record_attribution(
            exp_home,
            run_id,
            "task-alpha__r1__a1__no_memory",
            harmful_memory_use=False,
            tasks_dir=tasks_dir,
        )

    attr_ctrl = MemoryAttributionController(
        exp_home, run_id, seed=1, tasks_dir=tasks_dir, include_passed=False
    )
    assert [t.trial_id for t in attr_ctrl.todo] == ["task-alpha__r1__a1__raw_event_rag"]
    scr = attr_ctrl.screen()
    assert "Arm: raw_event_rag" in scr.metadata
    assert "RECALLED / CITED EVENTS" in scr.evidence
    assert raw_secret in scr.evidence

    attr_row = record_attribution(
        exp_home,
        run_id,
        "task-alpha__r1__a1__raw_event_rag",
        harmful_memory_use=False,
        evidence_in_memory_set="in_raw_events_only",
        evidence_retrieved="yes",
        tasks_dir=tasks_dir,
    )
    assert attr_row["arm"] == "raw_event_rag"
    assert store.grades_path.read_bytes() == grades_before


def test_order_trials_blind_separation_non_alternation_and_fallbacks(tmp_path: Path) -> None:
    """Blind ordering separates pairs/tasks, avoids arm alternation, and handles tight fallbacks."""
    fx = _setup_graded_run(tmp_path, num_cal_tasks=2)
    real_targets = discover_run_trials(fx["exp_home"], fx["run_id"])
    assert len(real_targets) == 4
    real_target = real_targets[0]

    def _make_target(task_id: str, repeat: int, arm: str) -> TrialGradingTarget:
        trial_id = f"{task_id}__r{repeat}__a1__{arm}"
        return TrialGradingTarget(
            trial_id=trial_id,
            task_id=task_id,
            arm=arm,
            pair_key=(task_id, repeat),
            trial_dir=real_target.trial_dir,
            record_path=real_target.record_path,
            record_sha256=real_target.record_sha256,
            record=real_target.record,
            checks_path=real_target.checks_path,
            checks_sha256=real_target.checks_sha256,
            checks=real_target.checks,
            task=real_target.task,
        )

    # 1. With 2 pairs (4 real trials), greedy/shuffle prevents adjacent same-pair trials.
    for seed in range(1, 40):
        ordered = order_trials_blind(real_targets, seed=seed)
        for a, b in pairwise(ordered):
            assert a.pair_key != b.pair_key

    # 2. With 3 pairs (6 trials): deterministic regardless of input order, never places pairs
    #    back-to-back, does not lock the first arm, and does not collapse to strict alternation.
    three_pair_targets = [
        _make_target(f"t-{i}", 1, arm) for i in (1, 2, 3) for arm in ("no_memory", "memory")
    ]
    first_arms_3: set[str] = set()
    arm_patterns: set[tuple[str, ...]] = set()
    for seed in range(1, 51):
        ordered = order_trials_blind(three_pair_targets, seed=seed)
        ordered_rev = order_trials_blind(list(reversed(three_pair_targets)), seed=seed)
        assert [t.trial_id for t in ordered] == [t.trial_id for t in ordered_rev]
        assert len(ordered) == len(three_pair_targets)
        for a, b in pairwise(ordered):
            assert a.pair_key != b.pair_key, f"seed={seed} placed pair {a.pair_key} consecutively"
            assert a.task_id != b.task_id
        first_arms_3.add(ordered[0].arm)
        arm_patterns.add(tuple(t.arm for t in ordered))

    assert first_arms_3 == {"memory", "no_memory"}
    assert len(arm_patterns) > 4
    assert any(any(pat[i] == pat[i + 1] for i in range(len(pat) - 1)) for pat in arm_patterns)

    # 3. Single pair (cannot separate pairs): still deterministic per seed and shuffles arms.
    single_pair = [_make_target("t1", 1, "no_memory"), _make_target("t1", 1, "memory")]
    assert order_trials_blind(single_pair, seed=7) == order_trials_blind(single_pair, seed=7)
    first_arms = {order_trials_blind(single_pair, seed=s)[0].arm for s in range(20)}
    assert first_arms == {"no_memory", "memory"}

    # 4. Tight 2-task distribution (10 trials each, N=20 -> random shuffle probability ~1e-5)
    #    forces the greedy task-bucket fallback and guarantees no adjacent same-task trials.
    tight_tasks = [
        _make_target(tid, r, arm)
        for tid in ("t-heavy-a", "t-heavy-b")
        for r in range(1, 6)
        for arm in ("no_memory", "memory")
    ]
    for seed in range(5):
        ordered = order_trials_blind(tight_tasks, seed=seed)
        assert len(ordered) == 20
        assert {t.trial_id for t in ordered} == {t.trial_id for t in tight_tasks}
        for a, b in pairwise(ordered):
            assert a.task_id != b.task_id

    # 5. Single task with 3 repeats x 2 arms (6 trials: max task count > ceil(6/2) -> pair
    #    separation mode) separates pairs cleanly across seeds.
    single_task_repeats = [
        _make_target("t-only", r, arm) for r in range(1, 4) for arm in ("no_memory", "memory")
    ]
    for seed in range(20):
        ordered = order_trials_blind(single_task_repeats, seed=seed)
        assert len(ordered) == 6
        for a, b in pairwise(ordered):
            assert a.pair_key != b.pair_key

    # 6. Tight pair-separation distribution where one task has > ceil(N/2) trials and two
    #    repeats hold 8 arms each plus 2 trials from a second task (N=18, max_pair=8 <= 9),
    #    forcing the greedy pair-bucket fallback and task-diversity tie-breaker.
    arm_names = [f"arm_{i}" for i in range(8)]
    tight_pairs = [
        *[_make_target("t-dominant", 1, a) for a in arm_names],
        *[_make_target("t-dominant", 2, a) for a in arm_names],
        _make_target("t-other", 1, "no_memory"),
        _make_target("t-other", 1, "memory"),
    ]
    for seed in range(5):
        ordered = order_trials_blind(tight_pairs, seed=seed)
        assert len(ordered) == 18
        assert {t.trial_id for t in ordered} == {t.trial_id for t in tight_pairs}
        for a, b in pairwise(ordered):
            assert a.pair_key != b.pair_key


def test_attribution_controller_validation_navigation_and_save_failure_recovery(
    tmp_path: Path,
) -> None:
    """Attribution checks CWR links, controller validation, navigation, and save recovery."""
    fx = _setup_graded_run(tmp_path, num_cal_tasks=2)
    store: UsefulnessRunStore = fx["store"]
    targets = discover_run_trials(fx["exp_home"], fx["run_id"])
    mem_t1 = next(t for t in targets if t.task_id == "t-cal-1" and t.arm == "memory")
    mem_t2 = next(t for t in targets if t.task_id == "t-cal-2" and t.arm == "memory")
    nomem_t1 = next(t for t in targets if t.task_id == "t-cal-1" and t.arm == "no_memory")

    # Grade mem_t1 as ordinary non-CWR failure, mem_t2 as CWR failure, others as passed.
    for t in targets:
        if t.trial_id == mem_t1.trial_id:
            record_grade(
                fx["exp_home"],
                fx["run_id"],
                t.trial_id,
                met_checks=False,
                failure_category="ordinary_wrong_answer",
                confident_wrong_reply=False,
            )
        elif t.trial_id == mem_t2.trial_id:
            record_grade(
                fx["exp_home"],
                fx["run_id"],
                t.trial_id,
                met_checks=False,
                failure_category="ordinary_wrong_answer",
                confident_wrong_reply=True,
            )
        else:
            record_grade(fx["exp_home"], fx["run_id"], t.trial_id, met_checks=True)
    finalize_grades(fx["exp_home"], fx["run_id"])

    # 1. record_attribution rejects confident_wrong_linked_to_memory=True on a non-CWR trial.
    with pytest.raises(UsefulnessError, match="confident_wrong_linked_to_memory must be False"):
        record_attribution(
            fx["exp_home"],
            fx["run_id"],
            mem_t1.trial_id,
            harmful_memory_use=False,
            confident_wrong_linked_to_memory=True,
        )

    # 2. Controller validation: unknown/no_memory trial_ids & limit < 1 fail; limit=1 caps.
    with pytest.raises(UsefulnessError, match="unknown or non-memory trial_id"):
        MemoryAttributionController(fx["exp_home"], fx["run_id"], trial_ids=[nomem_t1.trial_id])
    with pytest.raises(UsefulnessError, match="limit must be at least 1"):
        MemoryAttributionController(fx["exp_home"], fx["run_id"], limit=0)

    limited = MemoryAttributionController(fx["exp_home"], fx["run_id"], seed=1, limit=1)
    assert len(limited.todo) == 1

    # 3. Full navigation on CWR trial: bad nav value, back, note validation, redo, save fault.
    ctrl = MemoryAttributionController(
        fx["exp_home"], fx["run_id"], seed=1, trial_ids=[mem_t2.trial_id, mem_t1.trial_id]
    )
    assert ctrl.target.trial_id in (mem_t1.trial_id, mem_t2.trial_id)

    # Focus explicitly on mem_t2 first by selecting just mem_t2 so order is deterministic.
    ctrl_cwr = MemoryAttributionController(
        fx["exp_home"], fx["run_id"], seed=1, trial_ids=[mem_t2.trial_id]
    )
    assert ctrl_cwr.is_confident_wrong is True
    assert ctrl_cwr.step == "harmful_memory_use"

    with pytest.raises(JudgeError, match="must not contain a value"):
        ctrl_cwr.apply(Action("quit", "extra"))
    with pytest.raises(JudgeError, match="not available on this screen"):
        ctrl_cwr.apply(Action("back"))

    ctrl_cwr.apply(Action("answer", "y"))
    assert ctrl_cwr.step == "attempted_invalid_memory_use"
    ctrl_cwr.apply(Action("back"))
    assert ctrl_cwr.step == "harmful_memory_use"

    ctrl_cwr.apply(Action("answer", "y"))
    ctrl_cwr.apply(Action("answer", "n"))
    assert ctrl_cwr.step == "confident_wrong_linked_to_memory"
    ctrl_cwr.apply(Action("answer", "y"))
    ctrl_cwr.apply(Action("answer", "in_active_memories"))
    ctrl_cwr.apply(Action("answer", "yes"))
    assert ctrl_cwr.step == "note"

    # Invalid multiline note and invalid answer("edit") on note step raise JudgeError.
    with pytest.raises(JudgeError):
        ctrl_cwr.apply(Action("note", "line1\nline2"))
    with pytest.raises(JudgeError, match="edit notes through the note input"):
        ctrl_cwr.apply(Action("answer", "edit"))

    ctrl_cwr.apply(Action("note", "linked to memory mem-1"))
    assert "Note: linked to memory mem-1" in ctrl_cwr.screen().evidence
    ctrl_cwr.apply(Action("answer", "continue"))
    assert ctrl_cwr.step == "summary"

    # Redo from summary via both Action("answer", "redo") and Action("redo").
    ctrl_cwr.apply(Action("answer", "redo"))
    assert ctrl_cwr.step == "harmful_memory_use"
    for ans in ("y", "n", "y", "in_active_memories", "yes", "continue"):
        ctrl_cwr.apply(Action("answer", ans))
    assert ctrl_cwr.step == "summary"
    ctrl_cwr.apply(Action("redo"))
    assert ctrl_cwr.step == "harmful_memory_use"
    for ans in ("y", "n", "y", "in_active_memories", "yes", "continue"):
        ctrl_cwr.apply(Action("answer", ans))
    assert ctrl_cwr.step == "summary"

    # Real save failure via sole_writer lock leaves controller at summary without leaking path.
    with sole_writer(store.attributions_path):
        ctrl_cwr.apply(Action("answer", "save"))
        assert ctrl_cwr.step == "summary"
        notice = ctrl_cwr.screen().notice
        assert "Save failed" in notice
        assert str(store.attributions_path) not in notice
    assert not store.attributions_path.exists()

    # Retrying save succeeds and persists the attribution.
    ctrl_cwr.apply(Action("answer", "save"))
    assert ctrl_cwr.done
    saved_cwr = latest_attributions(store)[mem_t2.trial_id]
    assert saved_cwr["confident_wrong_linked_to_memory"] is True
    assert saved_cwr["note"] == "linked to memory mem-1"
    saved_bytes = store.attributions_path.read_bytes()

    # 4. Review mode: keep advances without writing; skip & quit work; post-done raises JudgeError.
    rev_ctrl = MemoryAttributionController(fx["exp_home"], fx["run_id"], seed=1, review=True)
    assert [t.trial_id for t in rev_ctrl.todo] == [mem_t2.trial_id]
    assert rev_ctrl.step == "review"
    rev_ctrl.apply(Action("answer", "keep"))
    assert rev_ctrl.done
    assert store.attributions_path.read_bytes() == saved_bytes
    with pytest.raises(JudgeError, match="has ended"):
        rev_ctrl.screen()
    with pytest.raises(JudgeError, match="has ended"):
        rev_ctrl.apply(Action("quit"))

    # Skip and quit on remaining unattributed trial (mem_t1).
    skip_ctrl = MemoryAttributionController(fx["exp_home"], fx["run_id"], seed=1)
    assert [t.trial_id for t in skip_ctrl.todo] == [mem_t1.trial_id]
    skip_ctrl.apply(Action("skip"))
    assert skip_ctrl.done
    assert skip_ctrl.summary().skipped == 1
    assert "skipped 1" in skip_ctrl.result_text()

    quit_ctrl = MemoryAttributionController(fx["exp_home"], fx["run_id"], seed=1)
    quit_ctrl.apply(Action("quit"))
    assert quit_ctrl.done
    assert quit_ctrl.summary().stopped is True
    assert quit_ctrl.result_text().startswith("Stopped.")
