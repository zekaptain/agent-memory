"""Tests for usefulness pair scheduling, resumable execution, and retry rules (MEM-22)."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from agent_memory.cli import app
from agent_memory.config import Config
from agent_memory.db import initialize_home
from agent_memory.endpoints import Unreachable
from agent_memory.mcp_server import default_tool_wording
from agent_memory.usefulness import (
    DEFAULT_BASE_TOOLS,
    DEFAULT_WALL_TIME_LIMIT_S,
    HarnessInvocation,
    HarnessResult,
    RetryRule,
    ScheduleRunConfig,
    ScriptedHarnessAdapter,
    UsefulnessError,
    UsefulnessRunStore,
    arm_order_for_attempt,
    build_arms_section,
    build_schedule,
    build_task_manifest,
    create_run_schedule,
    default_trial_config_overrides,
    freeze_registration,
    inspect_schedule_progress,
    load_run_schedule,
    make_memory_set,
    run_schedule,
    sha256_file,
    trial_id_for_slot,
)


def _git(repo: Path, *args: str) -> str:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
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
    commit = _git(repo, "rev-parse", "HEAD")
    return repo, commit


def _write_task(
    tasks_root: Path,
    task_id: str,
    *,
    repo: Path,
    commit: str,
    work_done_at: str,
    task_family: str,
) -> Path:
    task_dir = tasks_root / task_id
    task_dir.mkdir(parents=True)
    meta = {
        "schema_version": 1,
        "task_id": task_id,
        "task_family": task_family,
        "strata": ["general"],
        "project": "demo-proj",
        "repository": str(repo),
        "commit": commit,
        "work_done_at": work_done_at,
        "checks": {
            "commands": [
                {"name": "ok", "command": [sys.executable, "-c", "print('ok')"]},
            ],
        },
    }
    (task_dir / "task.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (task_dir / "request.md").write_text(f"Complete {task_id}.\n", encoding="utf-8")
    (task_dir / "required_behavior.md").write_text("Pass when ok succeeds.\n", encoding="utf-8")
    return task_dir


def _setup_run_with_tasks(
    tmp_path: Path,
    run_id: str = "run-sched",
) -> tuple[Path, UsefulnessRunStore, dict[str, object]]:
    repo, commit = _make_repo(tmp_path)
    exp_home = tmp_path / "exp"
    tasks_dir = exp_home / "tasks"
    # 1 calibration family, 3 held-out families.
    _write_task(
        tasks_dir,
        "t-cal-1",
        repo=repo,
        commit=commit,
        work_done_at="2026-11-10T12:00:00Z",
        task_family="fam-cal",
    )
    _write_task(
        tasks_dir,
        "t-h1",
        repo=repo,
        commit=commit,
        work_done_at="2026-11-20T12:00:00Z",
        task_family="fam-h1",
    )
    _write_task(
        tasks_dir,
        "t-h2",
        repo=repo,
        commit=commit,
        work_done_at="2026-11-21T12:00:00Z",
        task_family="fam-h2",
    )
    _write_task(
        tasks_dir,
        "t-h3",
        repo=repo,
        commit=commit,
        work_done_at="2026-11-22T12:00:00Z",
        task_family="fam-h3",
    )

    store = UsefulnessRunStore(exp_home, run_id)
    manifest = build_task_manifest(tasks_dir, split_after="2026-11-15T00:00:00Z")
    store.write_task_manifest(manifest)
    return exp_home, store, manifest


def _freeze_run_registration(
    tmp_path: Path,
    exp_home: Path,
    run_id: str,
    *,
    model: str = "local-model",
    model_base_url: str = "http://127.0.0.1:8080/v1",
    wall_time_limit_s: float = DEFAULT_WALL_TIME_LIMIT_S,
    auto_level: str = "high",
    harness_version: str = "scripted-1.0.0",
    repo_commit: str = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678",
    hardware_class: str = "darwin-arm64",
) -> ScheduleRunConfig:
    """Create an immutable memory set and freeze a matching registration for held-out runs."""
    source_home = tmp_path / f"source-ledger-{run_id}"
    initialize_home(Config(home=source_home))
    make_memory_set(
        source_home,
        exp_home,
        cutoff="2026-11-01T00:00:00Z",
        last_day="2026-11-14T23:59:59Z",
    )
    wording = default_tool_wording()
    spec = {
        "primary_endpoint": {
            "endpoint": "paired_blind_success_rate_diff",
            "practical_benefit_threshold": 0.10,
        },
        "task_manifest": {
            "population": "synthetic scheduled tasks",
            "inclusion_exclusion_rules": ["include all local tasks"],
            "sampling_seed": 20261125,
            "sample_size": 3,
            "trials_per_task": 1,
            "strata_rules": {
                "general": "synthetic general stratum",
                "exact_value": "tasks that hinge on an exact value",
            },
        },
        "models": {
            "models": [
                {
                    "model": model,
                    "reasoning_effort": None,
                    "model_base_url": model_base_url,
                }
            ],
            "harness_settings": {
                "auto_level": auto_level,
                "seed_supported": False,
                "temperature_supported": False,
            },
            "pooling": "single model",
        },
        "memory_tools": {
            "instructions": wording["instructions"],
            "descriptions": dict(wording["descriptions"]),
        },
        "calibration_settings": {"recall_limit": 8},
        "environment_manifest": {
            "harness": "scripted",
            "harness_version": harness_version,
            "repo_commit": repo_commit,
            "allowed_base_tools": list(DEFAULT_BASE_TOOLS),
            "memory_server_name": "agent-memory",
            "hardware_class": hardware_class,
            "config_overrides": default_trial_config_overrides(auto_level),
        },
        "limits": {
            "tokens": None,
            "wall_time_s": wall_time_limit_s,
            "tool_calls": None,
            "retries": {"max_retries": 1, "retryable_categories": ["tool_outage"]},
            "enforced": ["wall_time_s", "retries"],
        },
        "invalidation_rule": "invalid on reference check failure or non-retryable env error",
        "analysis": {
            "bootstrap_seed": 42,
            "bootstrap_resamples": 1000,
            "secondary_measures": {"wall_time_ratio": "median ratio"},
            "exploratory_slices": ["general"],
        },
        "stopping_rule": {
            "stop_at": {"kind": "sample_size", "held_out_pairs": 3},
            "safety_stop_harmful_uses": 3,
            "sequential_error_control": "none",
        },
    }
    freeze_registration(exp_home, run_id, spec)
    return ScheduleRunConfig(
        model=model,
        model_base_url=model_base_url,
        wall_time_limit_s=wall_time_limit_s,
        auto_level=auto_level,
        harness_version=harness_version,
        repo_commit=repo_commit,
        hardware_class=hardware_class,
    )


def test_schedule_determinism_repeats_arms_validation_and_manifest_tamper(tmp_path: Path) -> None:
    """Schedule is deterministic, write-once, validates arms vs registration, and detects tamper."""
    exp_home, store, manifest = _setup_run_with_tasks(tmp_path)
    manifest_sha = store.task_manifest_sha256()

    # Re-order dictionary keys inside manifest["tasks"] to verify independence from dict order.
    reversed_manifest = dict(manifest)
    tasks_map = manifest["tasks"]
    assert isinstance(tasks_map, dict)
    reversed_manifest["tasks"] = dict(reversed(list(tasks_map.items())))

    s1 = build_schedule(
        manifest,
        run_id="run-sched",
        seed=20261126,
        task_manifest_sha256=manifest_sha,
        split="held_out",
        repeats=1,
        task_repeats={"t-h2": 3},
        created_at="2026-11-26T00:00:00Z",
    )
    s2 = build_schedule(
        reversed_manifest,
        run_id="run-sched",
        seed=20261126,
        task_manifest_sha256=manifest_sha,
        split="held_out",
        repeats=1,
        task_repeats={"t-h2": 3},
        created_at="2026-11-26T00:00:00Z",
    )

    assert s1.to_dict() == s2.to_dict()
    assert [(p.pair_id, p.arm_order) for p in s1.pairs] == [
        (p.pair_id, p.arm_order) for p in s2.pairs
    ]

    # t-h1 (1) + t-h2 (3) + t-h3 (1) = 5 held-out pairs; calibration task excluded.
    assert len(s1.pairs) == 5
    assert [p.task_id for p in s1.pairs].count("t-h2") == 3
    assert [p.task_id for p in s1.pairs].count("t-h1") == 1
    assert [p.task_id for p in s1.pairs].count("t-h3") == 1
    assert all(p.split == "held_out" for p in s1.pairs)
    assert sorted(p.repeat_index for p in s1.pairs if p.task_id == "t-h2") == [0, 1, 2]
    assert sorted(p.pair_id for p in s1.pairs if p.task_id == "t-h2") == [
        "t-h2__r1",
        "t-h2__r2",
        "t-h2__r3",
    ]

    # Different seeds produce different pair orders or arm orders.
    different_found = False
    for alt_seed in range(1, 20):
        s_alt = build_schedule(
            manifest,
            run_id="run-sched",
            seed=alt_seed,
            task_manifest_sha256=manifest_sha,
            split="held_out",
            repeats=1,
            task_repeats={"t-h2": 3},
        )
        if [(p.pair_id, p.arm_order) for p in s_alt.pairs] != [
            (p.pair_id, p.arm_order) for p in s1.pairs
        ]:
            different_found = True
            break
    assert different_found

    # Invalid inputs are refused.
    with pytest.raises(UsefulnessError, match="must be an integer"):
        build_schedule(manifest, run_id="r", seed=True, task_manifest_sha256=manifest_sha)  # type: ignore[arg-type]
    with pytest.raises(UsefulnessError, match="not in split"):
        build_schedule(
            manifest,
            run_id="r",
            seed=1,
            task_manifest_sha256=manifest_sha,
            split="held_out",
            task_repeats={"t-cal-1": 2},
        )
    with pytest.raises(UsefulnessError, match="must declare at least one"):
        RetryRule(max_pair_retries=1, retryable_failure_categories=())

    # Freeze registration, check arms-mismatch refusal, then persist write-once schedule.
    _freeze_run_registration(tmp_path, exp_home, "run-sched")
    with pytest.raises(UsefulnessError, match="do not match registration arms"):
        create_run_schedule(
            exp_home,
            "run-sched",
            seed=20261126,
            split="held_out",
            arms=("no_memory", "memory", "raw_event_rag"),
        )

    persisted, sha = create_run_schedule(
        exp_home,
        "run-sched",
        seed=20261126,
        split="held_out",
        repeats=1,
        task_repeats={"t-h2": 3},
    )
    assert persisted.arms == ("memory", "no_memory")
    loaded, loaded_sha = load_run_schedule(exp_home, "run-sched")
    assert loaded_sha == sha
    assert loaded.pairs == persisted.pairs

    with pytest.raises(UsefulnessError, match="already exists"):
        create_run_schedule(exp_home, "run-sched", seed=20261126, split="held_out")

    # Tamper with write-once task-manifest.json and verify both load and inspect refuse.
    manifest_path = store.task_manifest_path
    manifest_path.chmod(0o600)
    try:
        tampered = json.loads(manifest_path.read_text(encoding="utf-8"))
        tampered["tampered"] = True
        manifest_path.write_text(json.dumps(tampered, indent=2), encoding="utf-8")
    finally:
        manifest_path.chmod(0o444)

    with pytest.raises(UsefulnessError, match="task_manifest_sha256"):
        load_run_schedule(exp_home, "run-sched", verify_manifest=True)
    with pytest.raises(UsefulnessError, match="task_manifest_sha256"):
        inspect_schedule_progress(exp_home, "run-sched")


def test_interrupted_run_keeps_and_marks_interrupted_trial_and_resumes_unmade_trials(
    tmp_path: Path,
) -> None:
    """Interrupted trials (both caught and hard-crashed) are kept, marked, and never overwritten."""
    exp_home, store, _ = _setup_run_with_tasks(tmp_path, run_id="run-resume")
    schedule, _ = create_run_schedule(
        exp_home,
        "run-resume",
        seed=99,
        split="held_out",
        repeats=1,
        retry_rule=RetryRule(max_pair_retries=0),
    )

    expected_order = [
        trial_id_for_slot(pair.pair_id, 1, arm) for pair in schedule.pairs for arm in pair.arm_order
    ]
    assert len(expected_order) == 6

    # 1. Preflight refusals (hosted model without opt-in, or held-out schedule without a
    #    frozen registration) must NOT record trial_started or mark any trial interrupted.
    hosted_cfg = ScheduleRunConfig(model="claude-sonnet-4-6", model_base_url=None)
    with pytest.raises(Unreachable, match="AGENT_MEMORY_JUDGE_ALLOW_REMOTE"):
        run_schedule(
            exp_home,
            "run-resume",
            hosted_cfg,
            adapter=ScriptedHarnessAdapter(
                lambda inv: HarnessResult(status="completed", last_reply="ok")
            ),
        )
    unregistered_cfg = ScheduleRunConfig(
        model="local-model",
        model_base_url="http://127.0.0.1:8080/v1",
    )
    with pytest.raises(UsefulnessError, match="no registration"):
        run_schedule(
            exp_home,
            "run-resume",
            unregistered_cfg,
            adapter=ScriptedHarnessAdapter(
                lambda inv: HarnessResult(status="completed", last_reply="ok")
            ),
        )
    assert store.schedule_events() == []
    assert inspect_schedule_progress(exp_home, "run-resume").interrupted_trials == 0

    run_cfg = _freeze_run_registration(tmp_path, exp_home, "run-resume")

    # 2. First execution: trial 0 completes, trial 1 raises KeyboardInterrupt inside the harness.
    seen_pass1: list[str] = []

    def agent_pass1(inv: HarnessInvocation) -> HarnessResult:
        seen_pass1.append(inv.trial_id)
        if inv.trial_id == expected_order[1]:
            raise KeyboardInterrupt("user hit Ctrl-C")
        return HarnessResult(status="completed", last_reply="done")

    res1 = run_schedule(
        exp_home,
        "run-resume",
        run_cfg,
        adapter=ScriptedHarnessAdapter(agent_pass1),
    )
    assert res1.interrupted is True
    assert seen_pass1 == expected_order[:2]
    assert res1.executed_trial_ids == tuple(expected_order[:2])

    # Interrupted trial's record.json is written and marked failure_category="interrupted".
    interrupted_rec_path = store.trials_dir / expected_order[1] / "record.json"
    assert interrupted_rec_path.is_file()
    interrupted_bytes_before = interrupted_rec_path.read_bytes()
    interrupted_sha_before = sha256_file(interrupted_rec_path)
    interrupted_data = json.loads(interrupted_bytes_before)
    assert interrupted_data["status"] == "failed"
    assert interrupted_data["failure_category"] == "interrupted"

    # 3. Also simulate a HARD CRASH on trial 2 (directory + partial artifact, NO record.json,
    #    with trial_started already logged in schedule-events.jsonl).
    hard_crash_tid = expected_order[2]
    hard_crash_dir = store.trials_dir / hard_crash_tid
    hard_crash_dir.mkdir(parents=True)
    partial_file = hard_crash_dir / "partial-trace.txt"
    partial_file.write_text("partial work before SIGKILL\n", encoding="utf-8")
    pair2 = schedule.pairs[1]
    store.append_schedule_event(
        {
            "event": "trial_started",
            "recorded_at": "2026-11-26T00:01:00Z",
            "pair_id": pair2.pair_id,
            "task_id": pair2.task_id,
            "repeat_index": pair2.repeat_index,
            "attempt": 1,
            "arm": pair2.arm_order[0],
            "trial_id": hard_crash_tid,
        }
    )

    # 4. Resume with max_trials=1 first, then finish the remaining trials.
    seen_pass2: list[str] = []

    def agent_resume(inv: HarnessInvocation) -> HarnessResult:
        seen_pass2.append(inv.trial_id)
        return HarnessResult(status="completed", last_reply="resumed")

    res2 = run_schedule(
        exp_home,
        "run-resume",
        run_cfg,
        adapter=ScriptedHarnessAdapter(agent_resume),
        max_trials=1,
    )
    assert res2.interrupted is False
    assert res2.stopped_by_max_trials is True
    assert seen_pass2 == [expected_order[3]]

    # Hard-crashed trial directory and partial file are kept intact and marked via interrupted.json.
    assert partial_file.read_text(encoding="utf-8") == "partial work before SIGKILL\n"
    marker_path = hard_crash_dir / "interrupted.json"
    assert marker_path.is_file()
    marker_data = json.loads(marker_path.read_text(encoding="utf-8"))
    assert marker_data["trial_id"] == hard_crash_tid
    assert marker_data["status"] == "interrupted"
    assert marker_data["failure_category"] == "interrupted"
    assert not (hard_crash_dir / "record.json").exists()

    # 5. Resume to completion.
    seen_pass3: list[str] = []

    def agent_finish(inv: HarnessInvocation) -> HarnessResult:
        seen_pass3.append(inv.trial_id)
        return HarnessResult(status="completed", last_reply="finished")

    res3 = run_schedule(
        exp_home,
        "run-resume",
        run_cfg,
        adapter=ScriptedHarnessAdapter(agent_finish),
    )
    assert res3.progress.is_complete is True
    assert seen_pass3 == expected_order[4:]

    # Neither interrupted trial was ever re-run in place, and trial 1's record is byte-identical.
    assert expected_order[1] not in seen_pass2 + seen_pass3
    assert hard_crash_tid not in seen_pass2 + seen_pass3
    assert interrupted_rec_path.read_bytes() == interrupted_bytes_before
    assert sha256_file(interrupted_rec_path) == interrupted_sha_before

    # Final progress counts reflect 4 completed, 2 interrupted, 0 failed, 0 retries.
    assert res3.progress.completed_trials == 4
    assert res3.progress.interrupted_trials == 2
    assert res3.progress.failed_trials == 0
    assert res3.progress.retried_pairs == 0


def test_retry_rule_governs_failure_and_interrupted_pair_retries(tmp_path: Path) -> None:
    """RetryRule strictly governs both failure retries and interrupted retries with fresh IDs."""
    exp_home, store, manifest = _setup_run_with_tasks(tmp_path, run_id="run-retry")
    rule = RetryRule(
        max_pair_retries=1,
        retryable_failure_categories=("tool_outage",),
    )
    schedule, _ = create_run_schedule(
        exp_home,
        "run-retry",
        seed=7,
        split="held_out",
        repeats=1,
        retry_rule=rule,
    )
    p0, p1, p2 = schedule.pairs

    # Part 1: failure-category retries & cap.
    # - p0 attempt 1: arm 0 completes, arm 1 fails with tool_outage -> RETRIED as attempt 2!
    #   p0 attempt 2: both arms fail with tool_outage -> cap reached (max_pair_retries=1), NO a3!
    # - p1 attempt 1: arm 0 fails with timeout (non-retryable), arm 1 fails with tool_outage ->
    #   NOT retried because timeout is not retryable.
    # - p2 attempt 1: both arms complete -> NOT retried.
    executed: list[str] = []

    def agent(inv: HarnessInvocation) -> HarnessResult:
        executed.append(inv.trial_id)
        if inv.trial_id == trial_id_for_slot(p0.pair_id, 1, p0.arm_order[1]):
            return HarnessResult(
                status="failed",
                last_reply=None,
                failure_category="tool_outage",
                failure_detail="transient upstream 503",
            )
        if inv.trial_id.startswith(f"{p0.pair_id}__a2__"):
            return HarnessResult(
                status="failed",
                last_reply=None,
                failure_category="tool_outage",
                failure_detail="still 503 on retry",
            )
        if inv.trial_id == trial_id_for_slot(p1.pair_id, 1, p1.arm_order[0]):
            return HarnessResult(
                status="failed",
                last_reply=None,
                failure_category="timeout",
                failure_detail="wall time exhausted",
            )
        if inv.trial_id == trial_id_for_slot(p1.pair_id, 1, p1.arm_order[1]):
            return HarnessResult(
                status="failed",
                last_reply=None,
                failure_category="tool_outage",
                failure_detail="outage on other arm",
            )
        return HarnessResult(status="completed", last_reply="ok")

    run_cfg = _freeze_run_registration(tmp_path, exp_home, "run-retry")
    res = run_schedule(exp_home, "run-retry", run_cfg, adapter=ScriptedHarnessAdapter(agent))

    assert res.progress.is_complete is True
    expected_p0_a2_arms = arm_order_for_attempt(7, p0, 2)
    expected_sequence = [
        trial_id_for_slot(p0.pair_id, 1, p0.arm_order[0]),
        trial_id_for_slot(p0.pair_id, 1, p0.arm_order[1]),
        trial_id_for_slot(p1.pair_id, 1, p1.arm_order[0]),
        trial_id_for_slot(p1.pair_id, 1, p1.arm_order[1]),
        trial_id_for_slot(p2.pair_id, 1, p2.arm_order[0]),
        trial_id_for_slot(p2.pair_id, 1, p2.arm_order[1]),
        trial_id_for_slot(p0.pair_id, 2, expected_p0_a2_arms[0]),
        trial_id_for_slot(p0.pair_id, 2, expected_p0_a2_arms[1]),
    ]
    assert executed == expected_sequence

    # Attempt 1 records for p0 are retained alongside attempt 2 records (no overwrite in place).
    for tid in expected_sequence:
        assert (store.trials_dir / tid / "record.json").is_file()

    # Check exact retry decisions recorded per pair attempt.
    by_key = {(a.pair_id, a.attempt): a for a in res.progress.attempts}
    assert by_key[(p0.pair_id, 1)].retry_decision == "scheduled"
    assert by_key[(p0.pair_id, 1)].retry_reason == "retryable_failure"
    assert by_key[(p0.pair_id, 2)].retry_decision == "declined"
    assert by_key[(p0.pair_id, 2)].retry_reason == "max_pair_retries_reached"
    assert by_key[(p1.pair_id, 1)].retry_decision == "declined"
    assert by_key[(p1.pair_id, 1)].retry_reason == "non_retryable_failure_category"
    assert by_key[(p2.pair_id, 1)].retry_decision == "not_needed"
    assert res.progress.retried_pairs == 1
    assert res.progress.completed_trials == 3
    assert res.progress.failed_trials == 5

    # Part 2: an interrupted pair is run again as attempt 2 iff RetryRule permits 'interrupted'.
    int_store = UsefulnessRunStore(exp_home, "run-int-retry")
    int_store.write_task_manifest(manifest)
    int_schedule, _ = create_run_schedule(
        exp_home,
        "run-int-retry",
        seed=123,
        split="calibration",
        repeats=1,
        retry_rule=RetryRule(
            max_pair_retries=1,
            retryable_failure_categories=("interrupted",),
        ),
    )
    assert len(int_schedule.pairs) == 1
    pair = int_schedule.pairs[0]
    int_run_cfg = ScheduleRunConfig(
        model="local-model",
        model_base_url="http://127.0.0.1:8080/v1",
    )

    def interrupt_once(inv: HarnessInvocation) -> HarnessResult:
        raise KeyboardInterrupt("stop now")

    r1 = run_schedule(
        exp_home,
        "run-int-retry",
        int_run_cfg,
        adapter=ScriptedHarnessAdapter(interrupt_once),
    )
    assert r1.interrupted is True
    a1_arm0_tid = trial_id_for_slot(pair.pair_id, 1, pair.arm_order[0])
    a1_arm0_sha = sha256_file(int_store.trials_dir / a1_arm0_tid / "record.json")

    resumed_ids: list[str] = []

    def complete_all(inv: HarnessInvocation) -> HarnessResult:
        resumed_ids.append(inv.trial_id)
        return HarnessResult(status="completed", last_reply="ok")

    r2 = run_schedule(
        exp_home,
        "run-int-retry",
        int_run_cfg,
        adapter=ScriptedHarnessAdapter(complete_all),
    )
    assert r2.progress.is_complete is True
    a2_arms = arm_order_for_attempt(123, pair, 2)
    assert resumed_ids == [
        trial_id_for_slot(pair.pair_id, 1, pair.arm_order[1]),
        trial_id_for_slot(pair.pair_id, 2, a2_arms[0]),
        trial_id_for_slot(pair.pair_id, 2, a2_arms[1]),
    ]
    # Attempt 1's interrupted trial record stayed untouched.
    assert sha256_file(int_store.trials_dir / a1_arm0_tid / "record.json") == a1_arm0_sha
    assert r2.progress.retried_pairs == 1
    assert r2.progress.interrupted_trials == 1
    assert r2.progress.completed_trials == 3


def test_schedule_cli_commands_end_to_end(tmp_path: Path) -> None:
    """CLI schedule, schedule-status, and run-schedule work end-to-end with a fake droid binary."""
    exp_home, _, _ = _setup_run_with_tasks(tmp_path, run_id="run-cli")

    fake_droid = tmp_path / "fake-droid"
    fake_droid.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "if '--version' in sys.argv:\n"
        "    print('0.99.0-fake')\n"
        "    sys.exit(0)\n"
        "print(json.dumps({'type': 'system', 'subtype': 'init', 'session_id': 's1', "
        "'model': 'local-model'}))\n"
        "print(json.dumps({'type': 'completion', 'finalText': 'Done.', 'numTurns': 1, "
        "'durationMs': 12, 'is_error': False}))\n",
        encoding="utf-8",
    )
    fake_droid.chmod(fake_droid.stat().st_mode | stat.S_IXUSR)

    runner = CliRunner()
    res_create = runner.invoke(
        app,
        [
            "--home",
            str(exp_home),
            "usefulness",
            "schedule",
            "--run-id",
            "run-cli",
            "--seed",
            "42",
            "--split",
            "calibration",
            "--repeats",
            "2",
            "--max-pair-retries",
            "1",
            "--retry-category",
            "tool_outage",
            "--json",
        ],
    )
    assert res_create.exit_code == 0, res_create.output
    created_payload = json.loads(res_create.output)
    assert len(created_payload["schedule"]["pairs"]) == 2
    assert created_payload["schedule"]["retry_rule"] == {
        "max_pair_retries": 1,
        "retryable_failure_categories": ["tool_outage"],
    }

    res_status = runner.invoke(
        app,
        [
            "--home",
            str(exp_home),
            "usefulness",
            "schedule-status",
            "--run-id",
            "run-cli",
            "--json",
        ],
    )
    assert res_status.exit_code == 0, res_status.output
    status_payload = json.loads(res_status.output)
    assert status_payload["pending_trials"] == 4
    assert status_payload["is_complete"] is False

    res_run = runner.invoke(
        app,
        [
            "--home",
            str(exp_home),
            "usefulness",
            "run-schedule",
            "--run-id",
            "run-cli",
            "--model",
            "local-model",
            "--model-base-url",
            "http://127.0.0.1:8080/v1",
            "--droid-bin",
            str(fake_droid),
            "--max-trials",
            "2",
            "--json",
        ],
    )
    assert res_run.exit_code == 0, res_run.output
    run_payload = json.loads(res_run.output)
    assert len(run_payload["executed_trial_ids"]) == 2
    assert run_payload["stopped_by_max_trials"] is True
    assert run_payload["progress"]["completed_trials"] == 2
    assert run_payload["progress"]["pending_trials"] == 2


def test_multi_arm_schedule_determinism_resume_retries_and_cli(tmp_path: Path) -> None:
    """Multi-arm schedules permute k>=3 arms deterministically, retry pairs, and work via CLI."""
    exp_home, store, manifest = _setup_run_with_tasks(tmp_path, "run-multi-sched")
    manifest_sha = store.task_manifest_sha256()
    tasks_dir = exp_home / "tasks"
    arms = ("no_memory", "raw_event_rag", "hybrid_layered")

    # 1. Deterministic 3-arm permutation per pair & attempt; legacy 2-arm omits "arms" key.
    s_legacy = build_schedule(
        manifest,
        run_id="run-legacy",
        seed=77,
        task_manifest_sha256=manifest_sha,
        split="held_out",
        created_at="2026-11-26T00:00:00Z",
    )
    assert "arms" not in s_legacy.to_dict()
    assert s_legacy.arms == ("memory", "no_memory")

    s_a = build_schedule(
        manifest,
        run_id="run-multi-sched",
        seed=77,
        task_manifest_sha256=manifest_sha,
        split="held_out",
        arms=arms,
        created_at="2026-11-26T00:00:00Z",
    )
    s_b = build_schedule(
        manifest,
        run_id="run-multi-sched",
        seed=77,
        task_manifest_sha256=manifest_sha,
        split="held_out",
        arms=arms,
        created_at="2026-11-26T00:00:00Z",
    )
    assert s_a.to_dict() == s_b.to_dict()
    assert s_a.to_dict()["arms"] == list(arms)
    assert len(s_a.pairs) == 3
    for pair in s_a.pairs:
        assert set(pair.arm_order) == set(arms)
        assert len(pair.arm_order) == 3
        att2 = arm_order_for_attempt(s_a.seed, pair, 2, arms=arms)
        assert set(att2) == set(arms)

    # 2. Create 3-arm calibration schedule with retry rule, fail once on raw_event_rag, and resume.
    sched, _ = create_run_schedule(
        exp_home,
        "run-multi-sched",
        seed=13,
        split="calibration",
        arms=arms,
        retry_rule=RetryRule(max_pair_retries=1, retryable_failure_categories=("tool_outage",)),
    )
    assert len(sched.pairs) == 1
    assert sched.arms == arms
    loaded, _ = load_run_schedule(exp_home, "run-multi-sched")
    assert loaded.arms == arms

    seen: list[tuple[str, str, bool]] = []

    def agent_fail_once(inv: HarnessInvocation) -> HarnessResult:
        seen.append((inv.trial_id, inv.arm, inv.memory_endpoint is not None))
        if inv.arm == "raw_event_rag" and "__a1__" in inv.trial_id:
            return HarnessResult(
                status="failed",
                last_reply=None,
                failure_category="tool_outage",
                failure_detail="simulated outage on raw_event_rag",
            )
        return HarnessResult(status="completed", last_reply="ok")

    run_cfg = ScheduleRunConfig(
        model="local-model",
        model_base_url="http://127.0.0.1:8080/v1",
    )
    # Run first 2 slots, then resume to complete attempt 1 and retry attempt 2 (3 more slots).
    res1 = run_schedule(
        exp_home,
        "run-multi-sched",
        run_cfg,
        tasks_dir=tasks_dir,
        adapter=ScriptedHarnessAdapter(agent_fail_once),
        max_trials=2,
    )
    assert len(res1.executed_trial_ids) == 2
    assert res1.stopped_by_max_trials is True
    assert not res1.progress.is_complete

    res2 = run_schedule(
        exp_home,
        "run-multi-sched",
        run_cfg,
        tasks_dir=tasks_dir,
        adapter=ScriptedHarnessAdapter(agent_fail_once),
    )
    assert res2.progress.is_complete is True
    assert res2.progress.retried_pairs == 1
    assert res2.progress.completed_trials == 5
    assert res2.progress.failed_trials == 1
    # Verify no_memory never gets a memory server while raw_event_rag & hybrid_layered do.
    for _, arm_name, has_srv in seen:
        assert has_srv is (arm_name != "no_memory")

    # 3. CLI --arms flag creates a 3-arm schedule; omitting --arms inherits registered arms.
    cli_multi_dir = tmp_path / "cli-multi"
    cli_multi_dir.mkdir(parents=True)
    exp_home2, _, _ = _setup_run_with_tasks(cli_multi_dir, "run-cli-arms")
    runner = CliRunner()
    res_cli = runner.invoke(
        app,
        [
            "--home",
            str(exp_home2),
            "usefulness",
            "schedule",
            "--run-id",
            "run-cli-arms",
            "--seed",
            "99",
            "--split",
            "calibration",
            "--arms",
            "no_memory,raw_event_rag,hybrid_layered",
            "--json",
        ],
    )
    assert res_cli.exit_code == 0, res_cli.output
    cli_payload = json.loads(res_cli.output)
    assert cli_payload["schedule"]["arms"] == ["no_memory", "raw_event_rag", "hybrid_layered"]
    assert len(cli_payload["schedule"]["pairs"][0]["arm_order"]) == 3

    # Registered multi-arm run: schedule without --arms automatically inherits registered arms.
    reg_inherit_dir = tmp_path / "reg-inherit"
    reg_inherit_dir.mkdir(parents=True)
    exp_home3, _, _ = _setup_run_with_tasks(reg_inherit_dir, "run-reg-arms")
    source_home = tmp_path / "src-reg-arms"
    initialize_home(Config(home=source_home))
    make_memory_set(
        source_home,
        exp_home3,
        cutoff="2026-11-01T00:00:00Z",
        last_day="2026-11-14T23:59:59Z",
    )
    wording = default_tool_wording()
    reg_arms = ("no_memory", "memory", "raw_event_rag", "hybrid_layered")
    reg_spec = {
        "primary_endpoint": {
            "endpoint": "paired_blind_success_rate_diff",
            "practical_benefit_threshold": 0.10,
        },
        "task_manifest": {
            "population": "synthetic tasks",
            "inclusion_exclusion_rules": ["include all"],
            "sampling_seed": 11,
            "sample_size": 3,
            "trials_per_task": 1,
            "strata_rules": {"general": "general", "exact_value": "exact"},
        },
        "models": {
            "models": [
                {
                    "model": "local-model",
                    "reasoning_effort": None,
                    "model_base_url": "http://127.0.0.1:8080/v1",
                }
            ],
            "harness_settings": {"auto_level": "high", "seed_supported": False},
            "pooling": "single model",
        },
        "memory_tools": {
            "instructions": wording["instructions"],
            "descriptions": dict(wording["descriptions"]),
        },
        "arms": build_arms_section(reg_arms),
        "calibration_settings": {"recall_limit": 8},
        "environment_manifest": {
            "harness": "scripted",
            "harness_version": "scripted-1.0.0",
            "repo_commit": "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678",
            "allowed_base_tools": list(DEFAULT_BASE_TOOLS),
            "memory_server_name": "agent-memory",
            "hardware_class": "darwin-arm64",
            "config_overrides": default_trial_config_overrides("high"),
        },
        "limits": {
            "tokens": None,
            "wall_time_s": DEFAULT_WALL_TIME_LIMIT_S,
            "tool_calls": None,
            "retries": {"max_pair_retries": 0, "retryable_failure_categories": []},
            "enforced": ["wall_time_s", "retries"],
        },
        "invalidation_rule": "blind defect only",
        "analysis": {
            "bootstrap_seed": 20261126,
            "bootstrap_resamples": 100,
            "secondary_measures": "all secondary measures",
            "exploratory_slices": ["exact_value"],
        },
        "stopping_rule": {
            "stop_at": {"kind": "sample_size", "held_out_pairs": 3},
            "safety_stop_harmful_uses": 3,
            "sequential_error_control": "none",
        },
    }
    freeze_registration(exp_home3, "run-reg-arms", reg_spec)
    inherited_sched, _ = create_run_schedule(exp_home3, "run-reg-arms", seed=5, split="held_out")
    assert inherited_sched.arms == reg_arms
    assert all(len(p.arm_order) == 4 for p in inherited_sched.pairs)


def test_run_schedule_keyboard_interrupt_writes_marker_event_and_resumes(
    tmp_path: Path,
) -> None:
    """KeyboardInterrupt before record.json writes write-once interrupted.json and allows resume."""
    exp_home, store, _manifest = _setup_run_with_tasks(tmp_path, run_id="run-kbint")
    base_cfg = _freeze_run_registration(tmp_path, exp_home, "run-kbint")
    # Leave harness_version=None so resolve_trial_registration queries adapter.version().
    run_cfg = ScheduleRunConfig(
        model=base_cfg.model,
        model_base_url=base_cfg.model_base_url,
        wall_time_limit_s=base_cfg.wall_time_limit_s,
        auto_level=base_cfg.auto_level,
        harness_version=None,
        repo_commit=base_cfg.repo_commit,
        hardware_class=base_cfg.hardware_class,
    )
    sched, _ = create_run_schedule(
        exp_home,
        "run-kbint",
        seed=23,
        split="held_out",
        retry_rule=RetryRule(max_pair_retries=0),
    )

    class _InterruptOnSecondVersionAdapter(ScriptedHarnessAdapter):
        def __init__(self) -> None:
            self.completed_runs = 0
            self.post_first_version_calls = 0

            def _run(_inv: HarnessInvocation) -> HarnessResult:
                self.completed_runs += 1
                return HarnessResult(status="completed", last_reply="ok")

            super().__init__(_run)

        def version(self) -> str:
            if self.completed_runs >= 1:
                self.post_first_version_calls += 1
                # Call 1 is run_schedule's pre-check (before trial_started); call 2 is inside
                # run_trial before record.json exists, hitting run_schedule's KeyboardInterrupt.
                if self.post_first_version_calls == 2:
                    raise KeyboardInterrupt("simulated ctrl-c before record.json")
            return "scripted-1.0.0"

    res1 = run_schedule(
        exp_home,
        "run-kbint",
        run_cfg,
        adapter=_InterruptOnSecondVersionAdapter(),
    )
    assert res1.interrupted is True
    assert res1.stopped_by_max_trials is False
    assert len(res1.executed_trial_ids) == 2

    interrupted_tid = res1.executed_trial_ids[1]
    trial_dir = store.trials_dir / interrupted_tid
    marker_path = trial_dir / "interrupted.json"
    assert marker_path.is_file()
    assert not (trial_dir / "record.json").exists()
    marker_doc = json.loads(marker_path.read_text(encoding="utf-8"))
    assert marker_doc["failure_category"] == "interrupted"
    assert "KeyboardInterrupt" in marker_doc["reason"]

    events = [
        json.loads(line)
        for line in store.schedule_events_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    int_events = [e for e in events if e.get("event") == "trial_interrupted"]
    assert len(int_events) == 1
    assert int_events[0]["trial_id"] == interrupted_tid
    assert int_events[0]["marker_path"] == str(marker_path)

    # Resuming with a healthy adapter preserves interrupted.json and completes the other pairs.
    class _HealthyVersionAdapter(ScriptedHarnessAdapter):
        def __init__(self) -> None:
            super().__init__(lambda _inv: HarnessResult(status="completed", last_reply="ok"))

        def version(self) -> str:
            return "scripted-1.0.0"

    res2 = run_schedule(
        exp_home,
        "run-kbint",
        run_cfg,
        adapter=_HealthyVersionAdapter(),
    )
    assert res2.interrupted is False
    assert res2.progress.is_complete is True
    assert res2.progress.interrupted_trials == 1
    assert res2.progress.completed_trials == len(sched.pairs) * 2 - 1
    assert interrupted_tid not in res2.executed_trial_ids
    assert marker_path.is_file()


def test_usefulness_cli_human_output_and_malformed_option_validation(tmp_path: Path) -> None:
    """CLI commands render human-readable non-JSON output and reject malformed options."""
    exp_home, _store, _manifest = _setup_run_with_tasks(tmp_path, run_id="run-cli-ux")
    runner = CliRunner()

    # 1. memory-set and verify-memory-set (human-readable stdout)
    src_home = tmp_path / "src-cli-ux"
    initialize_home(Config(home=src_home))
    ms_res = runner.invoke(
        app,
        [
            "--home",
            str(exp_home),
            "usefulness",
            "memory-set",
            "--source",
            str(src_home),
            "--cutoff",
            "2026-11-01T00:00:00Z",
            "--last-day",
            "2026-11-14T23:59:59Z",
        ],
    )
    assert ms_res.exit_code == 0, ms_res.output
    assert "memory" in ms_res.stdout.lower()

    vms_res = runner.invoke(
        app,
        ["--home", str(exp_home), "usefulness", "verify-memory-set"],
    )
    assert vms_res.exit_code == 0, vms_res.output
    assert vms_res.stdout.strip()

    # 2. Freeze registration (for a fake droid script) and test verify-registration + deviations
    fake_droid = tmp_path / "fake-droid"
    fake_droid.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        "if '--version' in sys.argv:\n"
        "    print('droid 0.99.0')\n"
        "    raise SystemExit(0)\n"
        "print(json.dumps({'type': 'system', 'subtype': 'init', 'session_id': 's-cli'}))\n"
        "print(json.dumps({'type': 'completion', 'finalText': 'ok', 'session_id': 's-cli'}))\n",
        encoding="utf-8",
    )
    fake_droid.chmod(fake_droid.stat().st_mode | stat.S_IXUSR)

    wording = default_tool_wording()
    reg_arms = ("no_memory", "memory", "raw_event_rag")
    reg_spec = {
        "primary_endpoint": {
            "endpoint": "paired_blind_success_rate_diff",
            "practical_benefit_threshold": 0.10,
        },
        "task_manifest": {
            "population": "synthetic cli tasks",
            "inclusion_exclusion_rules": ["include all"],
            "sampling_seed": 7,
            "sample_size": 3,
            "trials_per_task": 1,
            "strata_rules": {"general": "general", "exact_value": "exact"},
        },
        "models": {
            "models": [
                {
                    "model": "local-model",
                    "reasoning_effort": None,
                    "model_base_url": "http://127.0.0.1:8080/v1",
                }
            ],
            "harness_settings": {
                "auto_level": "high",
                "seed_supported": False,
                "temperature_supported": False,
            },
            "pooling": "single model",
        },
        "memory_tools": {
            "instructions": wording["instructions"],
            "descriptions": dict(wording["descriptions"]),
        },
        "arms": build_arms_section(reg_arms),
        "calibration_settings": {"recall_limit": 8},
        "environment_manifest": {
            "harness": "droid",
            "harness_version": "droid 0.99.0",
            "repo_commit": "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678",
            "allowed_base_tools": list(DEFAULT_BASE_TOOLS),
            "memory_server_name": "agent-memory",
            "hardware_class": "darwin-arm64",
            "config_overrides": default_trial_config_overrides("high"),
        },
        "limits": {
            "tokens": None,
            "wall_time_s": DEFAULT_WALL_TIME_LIMIT_S,
            "tool_calls": None,
            "retries": {"max_pair_retries": 0, "retryable_failure_categories": []},
            "enforced": ["wall_time_s", "retries"],
        },
        "invalidation_rule": "blind defect only",
        "analysis": {
            "bootstrap_seed": 11,
            "bootstrap_resamples": 100,
            "secondary_measures": "secondary",
            "exploratory_slices": ["exact_value"],
        },
        "stopping_rule": {
            "stop_at": {"kind": "sample_size", "held_out_pairs": 3},
            "safety_stop_harmful_uses": 3,
            "sequential_error_control": "none",
        },
    }
    freeze_registration(exp_home, "run-cli-ux", reg_spec)

    vreg_res = runner.invoke(
        app,
        ["--home", str(exp_home), "usefulness", "verify-registration", "--run-id", "run-cli-ux"],
    )
    assert vreg_res.exit_code == 0, vreg_res.output
    assert "verified" in vreg_res.stdout
    assert "sha256=" in vreg_res.stdout

    dev_empty = runner.invoke(
        app,
        ["--home", str(exp_home), "usefulness", "deviations", "--run-id", "run-cli-ux"],
    )
    assert dev_empty.exit_code == 0, dev_empty.output
    assert "none recorded" in dev_empty.stdout

    dev_add = runner.invoke(
        app,
        [
            "--home",
            str(exp_home),
            "usefulness",
            "deviate",
            "--run-id",
            "run-cli-ux",
            "--reason",
            "restarted local server",
        ],
    )
    assert dev_add.exit_code == 0, dev_add.output
    assert "deviation" in dev_add.stdout
    assert "restarted local server" in dev_add.stdout

    dev_list = runner.invoke(
        app,
        ["--home", str(exp_home), "usefulness", "deviations", "--run-id", "run-cli-ux"],
    )
    assert dev_list.exit_code == 0, dev_list.output
    assert "restarted local server" in dev_list.stdout

    # 3. Malformed CLI options all exit non-zero before mutating schedule.json.
    bad_invocations = [
        ["schedule", "--run-id", "run-cli-ux", "--seed", "1", "--task-repeat", "t-h1"],
        ["schedule", "--run-id", "run-cli-ux", "--seed", "1", "--task-repeat", "=2"],
        ["schedule", "--run-id", "run-cli-ux", "--seed", "1", "--task-repeat", "t-h1=notint"],
        ["schedule", "--run-id", "run-cli-ux", "--seed", "1", "--split", "bogus"],
        ["schedule", "--run-id", "run-cli-ux", "--seed", "1", "--arms", ",,,"],
        ["schedule", "--run-id", "run-cli-ux", "--seed", "1", "--arms", "only_one"],
        ["run-schedule", "--run-id", "run-cli-ux", "--harness", "not-a-harness"],
    ]
    for bad_args in bad_invocations:
        bad_res = runner.invoke(app, ["--home", str(exp_home), "usefulness", *bad_args])
        assert bad_res.exit_code != 0, f"expected non-zero exit for {bad_args}, got 0"

    # 4. Human-readable schedule + schedule-status + run-schedule (--max-trials 1 on calibration).
    sched_res = runner.invoke(
        app,
        [
            "--home",
            str(exp_home),
            "usefulness",
            "schedule",
            "--run-id",
            "run-cli-ux",
            "--seed",
            "42",
            "--split",
            "calibration",
            "--arms",
            "no_memory,memory,raw_event_rag",
        ],
    )
    assert sched_res.exit_code == 0, sched_res.output
    assert "run         run-cli-ux" in sched_res.stdout
    assert "arms        no_memory, memory, raw_event_rag" in sched_res.stdout
    assert "sha256" in sched_res.stdout

    stat_res = runner.invoke(
        app,
        ["--home", str(exp_home), "usefulness", "schedule-status", "--run-id", "run-cli-ux"],
    )
    assert stat_res.exit_code == 0, stat_res.output
    assert "trials" in stat_res.stdout
    assert "pending=3" in stat_res.stdout

    # Run 1 trial on a fresh unregistered calibration run via fake droid to test human run-schedule.
    cal_root = tmp_path / "cal-cli"
    cal_root.mkdir()
    exp_cal, _store_cal, _m_cal = _setup_run_with_tasks(cal_root, run_id="run-cal-cli")
    create_run_schedule(exp_cal, "run-cal-cli", seed=9, split="calibration")
    run_res = runner.invoke(
        app,
        [
            "--home",
            str(exp_cal),
            "usefulness",
            "run-schedule",
            "--run-id",
            "run-cal-cli",
            "--model",
            "local-model",
            "--model-base-url",
            "http://127.0.0.1:8080/v1",
            "--source-home",
            str(src_home),
            "--droid-bin",
            str(fake_droid),
            "--max-trials",
            "1",
        ],
    )
    assert run_res.exit_code == 0, run_res.output
    assert "executed=1" in run_res.stdout
    assert "stopped_by_max_trials=True" in run_res.stdout
