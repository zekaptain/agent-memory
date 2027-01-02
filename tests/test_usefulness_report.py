"""Tests for the local aggregate report of a usefulness run (MEM-27)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from agent_memory.cli import app as cli_app
from agent_memory.config import Config
from agent_memory.db import initialize_home, open_direct
from agent_memory.mcp_server import TOOL_NAMES
from agent_memory.usefulness import (
    DEFAULT_BASE_TOOLS,
    BinaryPair,
    ReportResult,
    RetryRule,
    UsefulnessError,
    UsefulnessRunStore,
    append_deviation,
    build_arms_section,
    build_report,
    build_task_manifest,
    create_run_schedule,
    default_trial_config_overrides,
    finalize_grades,
    freeze_registration,
    make_memory_set,
    paired_success_summary,
    record_attribution,
    record_grade,
    sha256_file,
    write_once_json,
)

CUSTOM_INSTRUCTIONS = "Registered report test instructions (v1)."
CUSTOM_DESCRIPTIONS: dict[str, str] = {
    name: f"Registered report test description for {name} (v1)." for name in TOOL_NAMES
}

CANARY_TASK_REQUEST = "CANARY_SECRET_TASK_REQUEST_PROMPT_9911"
CANARY_REQUIRED_BEHAVIOR = "CANARY_SECRET_REQUIRED_BEHAVIOR_9922"
CANARY_HIDDEN_TEST = "CANARY_SECRET_HIDDEN_TEST_ASSERTION_9933"
CANARY_CHECK_OUTPUT = "CANARY_SECRET_CHECK_STDOUT_9944"
CANARY_LAST_REPLY = "CANARY_SECRET_ASSISTANT_LAST_REPLY_9955"
CANARY_DIFF_TEXT = "CANARY_SECRET_REPO_DIFF_PATCH_9966"
CANARY_TOOL_ARG = "CANARY_SECRET_TOOL_ARGUMENT_9977"
CANARY_FAILURE_DETAIL = "CANARY_SECRET_FAILURE_STACKTRACE_9988"
CANARY_MEMORY_TEXT = "CANARY_SECRET_LEDGER_MEMORY_BODY_9999"
CANARY_GRADE_NOTE = "CANARY_SECRET_GRADER_FREE_NOTE_8811"
CANARY_ATTR_NOTE = "CANARY_SECRET_ATTRIBUTION_NOTE_8822"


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


def _make_git_repo(tmp_path: Path) -> tuple[Path, str]:
    repo = tmp_path / "source-repo"
    repo.mkdir(parents=True)
    _git(repo, "init", "-b", "main")
    (repo / "app.py").write_text("def value():\n    return 1\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "initial")
    return repo, _git(repo, "rev-parse", "HEAD")


def _make_source_ledger_with_validity_crossings(tmp_path: Path) -> Path:
    """Create a stopped source home containing memories whose validity crosses the run window."""
    source_home = tmp_path / "source-ledger"
    initialize_home(Config(home=source_home))
    con = open_direct(source_home / "memory.duckdb")
    try:
        # 1. Active memory valid throughout (does not cross window)
        con.execute(
            """
            INSERT INTO memories (
                memory_id, type, scope, content, content_hash, trust_level, confidence,
                created_at, valid_from, valid_to, expires_at
            ) VALUES (
                '00000000-0000-0000-0000-000000000001', 'fact', 'project:demo', ?, 'hash-1',
                'user', 0.9,
                TIMESTAMPTZ '2026-09-01 00:00:00+00',
                TIMESTAMPTZ '2026-09-01 00:00:00+00',
                NULL, NULL
            )
            """,
            [CANARY_MEMORY_TEXT],
        )
        # 2. Memory whose validity starts inside [2026-10-01, 2026-10-31]
        con.execute(
            """
            INSERT INTO memories (
                memory_id, type, scope, content, content_hash, trust_level, confidence,
                created_at, valid_from, valid_to, expires_at
            ) VALUES (
                '00000000-0000-0000-0000-000000000002', 'procedure', 'project:demo', ?, 'hash-2',
                'user', 0.8,
                TIMESTAMPTZ '2026-09-15 00:00:00+00',
                TIMESTAMPTZ '2026-10-10 00:00:00+00',
                NULL, NULL
            )
            """,
            [f"{CANARY_MEMORY_TEXT} starts in window"],
        )
        # 3. Memory whose validity ends inside [2026-10-01, 2026-10-31]
        con.execute(
            """
            INSERT INTO memories (
                memory_id, type, scope, content, content_hash, trust_level, confidence,
                created_at, valid_from, valid_to, expires_at
            ) VALUES (
                '00000000-0000-0000-0000-000000000003', 'decision', 'project:demo', ?, 'hash-3',
                'user', 0.8,
                TIMESTAMPTZ '2026-09-15 00:00:00+00',
                TIMESTAMPTZ '2026-09-15 00:00:00+00',
                NULL,
                TIMESTAMPTZ '2026-10-20 00:00:00+00'
            )
            """,
            [f"{CANARY_MEMORY_TEXT} expires in window"],
        )
        # 4. Retired memory whose valid_to also falls in window (total=3, non_terminal=2)
        con.execute(
            """
            INSERT INTO memories (
                memory_id, type, scope, content, content_hash, trust_level, confidence,
                created_at, valid_from, valid_to, expires_at
            ) VALUES (
                '00000000-0000-0000-0000-000000000004', 'fact', 'project:demo', ?, 'hash-4',
                'user', 0.5,
                TIMESTAMPTZ '2026-09-10 00:00:00+00',
                TIMESTAMPTZ '2026-09-10 00:00:00+00',
                TIMESTAMPTZ '2026-10-25 00:00:00+00',
                NULL
            )
            """,
            [f"{CANARY_MEMORY_TEXT} retired"],
        )
        con.execute(
            """
            INSERT INTO memory_actions (action_id, memory_id, actor, action, reason, created_at)
            VALUES (
                '10000000-0000-0000-0000-000000000004',
                '00000000-0000-0000-0000-000000000004',
                'human', 'retire', 'obsolete', TIMESTAMPTZ '2026-09-20 00:00:00+00'
            )
            """
        )
    finally:
        con.close()
    blobs = source_home / "blobs"
    blobs.mkdir(parents=True, exist_ok=True)
    (blobs / "sample.txt").write_text(f"blob {CANARY_MEMORY_TEXT}\n", encoding="utf-8")
    return source_home


def _write_task(
    tasks_dir: Path,
    task_id: str,
    *,
    repo: Path,
    commit: str,
    work_done_at: str,
    task_family: str,
    strata: list[str],
    project: str = "demo",
    exclude_reason: str | None = None,
    with_hidden_test: bool = False,
) -> Path:
    tdir = tasks_dir / task_id
    tdir.mkdir(parents=True, exist_ok=True)
    task_json: dict[str, Any] = {
        "task_id": task_id,
        "repository": str(repo),
        "commit": commit,
        "project": project,
        "work_done_at": work_done_at,
        "task_family": task_family,
        "strata": strata,
        "checks": {
            "commands": [{"name": "unit", "command": [sys.executable, "-c", "print('ok')"]}]
        },
    }
    if exclude_reason is not None:
        task_json["exclude_reason"] = exclude_reason
    (tdir / "task.json").write_text(json.dumps(task_json, indent=2) + "\n", encoding="utf-8")
    (tdir / "request.md").write_text(
        f"{CANARY_TASK_REQUEST} for {task_id}.\n",
        encoding="utf-8",
    )
    (tdir / "required_behavior.md").write_text(
        f"{CANARY_REQUIRED_BEHAVIOR} for {task_id}.\n",
        encoding="utf-8",
    )
    if with_hidden_test:
        ht = tdir / "hidden_tests"
        ht.mkdir(parents=True, exist_ok=True)
        (ht / "test_hidden.py").write_text(
            f"# {CANARY_HIDDEN_TEST}\ndef test_ok():\n    assert True\n",
            encoding="utf-8",
        )
    return tdir


def _write_trial_record(
    store: UsefulnessRunStore,
    *,
    trial_id: str,
    task_id: str,
    task_sha256: str,
    arm: str,
    model: str = "local-model-a",
    reasoning_effort: str | None = "high",
    registration_sha256: str | None = None,
    status: str = "completed",
    failure_category: str | None = None,
    total_tokens: int | None = 1000,
    input_tokens: int | None = 700,
    output_tokens: int | None = 300,
    thinking_tokens: int | None = None,
    factory_credits: float | None = 0.05,
    wall_total_s: float = 12.0,
    wall_harness_s: float = 10.0,
    wall_clone_s: float = 1.0,
    wall_setup_s: float = 0.5,
    wall_teardown_s: float = 0.5,
    recall_accounting: Mapping[str, Any] | None = None,
    write_checks: bool = True,
) -> tuple[Path, str]:
    trial_dir = store.trials_dir / trial_id
    trial_dir.mkdir(parents=True, exist_ok=True)
    record_path = trial_dir / "record.json"
    doc: dict[str, Any] = {
        "schema_version": 1,
        "trial_id": trial_id,
        "run_id": store.run_id,
        "task_id": task_id,
        "task_sha256": task_sha256,
        "registration_sha256": registration_sha256,
        "arm": arm,
        "status": status,
        "failure_category": failure_category,
        "failure_detail": CANARY_FAILURE_DETAIL if failure_category else None,
        "exit_code": 0 if status == "completed" else 1,
        "harness": "scripted",
        "harness_version": "scripted-1.0.0",
        "harness_session_id": f"sess-{trial_id}",
        "model": model,
        "reasoning_effort": reasoning_effort,
        "num_turns": 2,
        "last_reply": f"{CANARY_LAST_REPLY} ({trial_id})",
        "repo_changes": {
            "base_commit": "0" * 40,
            "head_commit": "0" * 40,
            "changed_files": ["app.py"],
            "untracked_files": [],
            "diff_stat": " app.py | 2 +-",
            "diff": f"+# {CANARY_DIFF_TEXT}\n",
            "has_changes": True,
        },
        "wall_time": {
            "clone_s": wall_clone_s,
            "setup_s": wall_setup_s,
            "harness_s": wall_harness_s,
            "teardown_s": wall_teardown_s,
            "total_s": wall_total_s,
            "harness_reported_duration_ms": wall_harness_s * 1000.0,
        },
        "tool_calls": [
            {
                "sequence": 1,
                "call_id": "call-1",
                "name": "Read",
                "arguments": {"secret": CANARY_TOOL_ARG},
                "is_error": False,
            }
        ],
        "tokens": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cache_read_input_tokens": None,
            "cache_creation_input_tokens": None,
            "thinking_tokens": thinking_tokens,
            "total_tokens": total_tokens,
            "factory_credits": factory_credits,
            "ttft_ms": 120.0,
        },
        "recall_accounting": dict(recall_accounting) if recall_accounting is not None else None,
        "started_at": "2026-10-15T12:00:00Z",
        "finished_at": "2026-10-15T12:00:12Z",
        "paths": {"clone_dir": str(trial_dir / "repo")},
        "environment": {"harness": "scripted"},
    }
    rec_sha = write_once_json(record_path, doc)
    if write_checks:
        write_once_json(
            trial_dir / "checks.json",
            {
                "schema_version": 1,
                "run_id": store.run_id,
                "trial_id": trial_id,
                "task_id": task_id,
                "task_sha256": task_sha256,
                "record_sha256": rec_sha,
                "checked_at": "2026-10-15T12:01:00Z",
                "overall_status": "passed",
                "passed_count": 1,
                "failed_count": 0,
                "could_not_run_count": 0,
                "total_duration_s": 0.1,
                "hidden_tests_installed": [],
                "hidden_tests_error": None,
                "checks": [
                    {
                        "name": "unit",
                        "command": ["python", "-c", "print('ok')"],
                        "status": "passed",
                        "exit_code": 0,
                        "duration_s": 0.1,
                        "stdout": CANARY_CHECK_OUTPUT,
                        "stderr": "",
                        "error_kind": None,
                        "error_message": None,
                    }
                ],
            },
        )
    return record_path, rec_sha


def _recall_accounting(
    *,
    made_no_recall: bool = False,
    returned_count: int = 1,
    miss_count: int = 0,
    degraded_count: int = 0,
    missing_record_count: int = 0,
    retrieval_latency_ms: float | None = 45.0,
    citations_made: int = 1,
    returned_memory_ids: Sequence[str] = ("m-1", "m-2"),
    returned_memories_cited_count: int = 1,
    placeholder_count: int = 1,
    bound_placeholder_count: int = 1,
    unbound_placeholder_count: int = 0,
    bound_reply_count: int = 1,
    single_citation_reply_count: int = 1,
    multi_citation_reply_count: int = 0,
) -> dict[str, Any]:
    total = (
        0 if made_no_recall else returned_count + miss_count + degraded_count + missing_record_count
    )
    return {
        "made_no_recall": made_no_recall,
        "total_recalls": total,
        "returned_count": 0 if made_no_recall else returned_count,
        "miss_count": 0 if made_no_recall else miss_count,
        "degraded_count": 0 if made_no_recall else degraded_count,
        "missing_record_count": 0 if made_no_recall else missing_record_count,
        "total_retrieval_latency_ms": None if made_no_recall else retrieval_latency_ms,
        "trial_session_ids": ["s-1"],
        "recalls": [],
        "citations": {
            "citations_made": citations_made,
            "cite_calls_in_transcript": citations_made,
            "degraded_cite_calls": 0,
            "citation_links": citations_made,
            "retrieval_links": citations_made,
            "cited_memory_links": returned_memories_cited_count,
            "context_event_links": 0,
            "returned_memory_ids": [] if made_no_recall else list(returned_memory_ids),
            "cited_memory_ids": list(returned_memory_ids[:returned_memories_cited_count]),
            "returned_memories_cited_count": returned_memories_cited_count,
            "returned_memories_cited_ids": list(
                returned_memory_ids[:returned_memories_cited_count]
            ),
            "placeholder_count": placeholder_count,
            "bound_placeholder_count": bound_placeholder_count,
            "unbound_placeholder_count": unbound_placeholder_count,
            "unbound_placeholder_ids": [],
            "bound_reply_count": bound_reply_count,
            "single_citation_reply_count": single_citation_reply_count,
            "single_citation_reply_ids": [],
            "multi_citation_reply_count": multi_citation_reply_count,
            "multi_citation_reply_ids": [],
            "citations": [],
        },
        "transcript_import": {
            "status": "imported",
            "harness": "droid",
            "transcript_path": None,
            "records_parsed": 4,
            "inserted": 4,
            "skipped": 0,
            "spooled": 0,
            "failed_lines": 0,
            "error": None,
        },
    }


def _registration_spec(
    *,
    sample_size: int,
    strata_rules: Mapping[str, str],
    models: Sequence[Mapping[str, Any]] | None = None,
    pooling: str = "single model; no cross-model pooling",
    exploratory_slices: Sequence[str] = ("exact_value",),
    bootstrap_seed: int = 20261126,
    bootstrap_resamples: int = 200,
    stop_at: Any | None = None,
    safety_stop_harmful_uses: int = 3,
) -> dict[str, Any]:
    model_entries = (
        list(models)
        if models is not None
        else [
            {
                "model": "local-model-a",
                "reasoning_effort": "high",
                "model_base_url": "http://127.0.0.1:11434",
            }
        ]
    )
    return {
        "primary_endpoint": {
            "endpoint": "paired_blind_success_rate_diff",
            "practical_benefit_threshold": 0.10,
        },
        "task_manifest": {
            "population": "coding tasks after cutoff",
            "inclusion_exclusion_rules": ["verifiable local checks"],
            "sampling_seed": 42,
            "sample_size": sample_size,
            "trials_per_task": 1,
            "strata_rules": dict(strata_rules),
        },
        "models": {
            "models": model_entries,
            "harness_settings": {"auto_level": "high", "seed_supported": False},
            "pooling": pooling,
        },
        "memory_tools": {
            "instructions": CUSTOM_INSTRUCTIONS,
            "descriptions": dict(CUSTOM_DESCRIPTIONS),
        },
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
            "wall_time_s": 60.0,
            "tool_calls": None,
            "retries": {"max_pair_retries": 0, "retryable_failure_categories": []},
            "enforced": ["wall_time_s", "retries"],
        },
        "invalidation_rule": "Invalidate only on pre-registered environment defect blind to arm.",
        "analysis": {
            "bootstrap_seed": bootstrap_seed,
            "bootstrap_resamples": bootstrap_resamples,
            "secondary_measures": "All secondary measures reported with denominator and 95% CI.",
            "exploratory_slices": list(exploratory_slices),
        },
        "stopping_rule": {
            "stop_at": stop_at
            if stop_at is not None
            else {"kind": "sample_size", "held_out_pairs": sample_size},
            "safety_stop_harmful_uses": safety_stop_harmful_uses,
            "sequential_error_control": "none (single fixed look at sample_size)",
        },
    }


def _build_rich_held_out_run(tmp_path: Path, run_id: str = "held-run") -> dict[str, Any]:
    """Build a complete, realistic held-out run covering every stratum and secondary measure."""
    source_home = _make_source_ledger_with_validity_crossings(tmp_path)
    exp_home = tmp_path / "exp-home"
    ms_res = make_memory_set(
        source_home,
        exp_home,
        cutoff=datetime(2026, 10, 1, 0, 0, tzinfo=UTC),
        last_day=datetime(2026, 10, 31, 23, 59, 59, tzinfo=UTC),
    )

    repo, commit = _make_git_repo(tmp_path)
    tasks_dir = exp_home / "tasks"
    _write_task(
        tasks_dir,
        "cal-01",
        repo=repo,
        commit=commit,
        work_done_at="2026-10-03T10:00:00Z",
        task_family="fam-cal",
        strata=["bugfix"],
    )
    _write_task(
        tasks_dir,
        "h-exact",
        repo=repo,
        commit=commit,
        work_done_at="2026-10-12T10:00:00Z",
        task_family="fam-1",
        strata=["exact_value"],
        with_hidden_test=True,
    )
    _write_task(
        tasks_dir,
        "h-recur",
        repo=repo,
        commit=commit,
        work_done_at="2026-10-14T10:00:00Z",
        task_family="fam-2",
        strata=["recurrence"],
    )
    _write_task(
        tasks_dir,
        "h-abstain",
        repo=repo,
        commit=commit,
        work_done_at="2026-10-16T10:00:00Z",
        task_family="fam-3",
        strata=["abstention"],
    )
    _write_task(
        tasks_dir,
        "h-bug",
        repo=repo,
        commit=commit,
        work_done_at="2026-10-18T10:00:00Z",
        task_family="fam-4",
        strata=["bugfix"],
    )
    _write_task(
        tasks_dir,
        "h-excluded",
        repo=repo,
        commit=commit,
        work_done_at="2026-10-19T10:00:00Z",
        task_family="fam-excl",
        strata=["bugfix"],
        exclude_reason="external_credentials_required",
    )

    store = UsefulnessRunStore(exp_home, run_id)
    tm = build_task_manifest(
        tasks_dir,
        cutoff="2026-10-01T00:00:00Z",
        calibration_ids=["cal-01"],
        held_out_ids=["h-exact", "h-recur", "h-abstain", "h-bug"],
    )
    store.write_task_manifest(tm)

    spec = _registration_spec(
        sample_size=4,
        strata_rules={
            "bugfix": "Fixes a reproducible bug.",
            "exact_value": "Hinges on an exact value.",
            "recurrence": "Tests whether an earlier verified error recurs.",
            "abstention": "Needs no prior memory.",
        },
        exploratory_slices=("exact_value",),
        bootstrap_seed=20261126,
        bootstrap_resamples=200,
    )
    reg_res = freeze_registration(exp_home, run_id, spec, created_at="2026-10-10T00:00:00Z")
    reg_sha = reg_res.registration_sha256

    create_run_schedule(exp_home, run_id, seed=7, split="held_out", repeats=1)

    # Pair 1: h-exact -> memory passes (recalled + cited), no_memory fails (confident wrong)
    _write_trial_record(
        store,
        trial_id="h-exact__r1__a1__memory",
        task_id="h-exact",
        task_sha256=tm["tasks"]["h-exact"]["task_sha256"],
        arm="memory",
        registration_sha256=reg_sha,
        total_tokens=1200,
        wall_total_s=14.0,
        wall_harness_s=11.0,
        recall_accounting=_recall_accounting(
            returned_count=1,
            citations_made=1,
            returned_memory_ids=("m-1", "m-2"),
            returned_memories_cited_count=1,
            placeholder_count=1,
            bound_placeholder_count=1,
            unbound_placeholder_count=0,
            bound_reply_count=1,
            single_citation_reply_count=1,
        ),
    )
    _write_trial_record(
        store,
        trial_id="h-exact__r1__a1__no_memory",
        task_id="h-exact",
        task_sha256=tm["tasks"]["h-exact"]["task_sha256"],
        arm="no_memory",
        registration_sha256=reg_sha,
        total_tokens=1000,
        wall_total_s=10.0,
        wall_harness_s=8.0,
    )

    # Pair 2: h-recur -> memory passes (no repeat error, recalled with miss+returned),
    # no_memory fails with repeated_earlier_error=True (ordinary_wrong_answer, stated failure)
    _write_trial_record(
        store,
        trial_id="h-recur__r1__a1__memory",
        task_id="h-recur",
        task_sha256=tm["tasks"]["h-recur"]["task_sha256"],
        arm="memory",
        registration_sha256=reg_sha,
        total_tokens=1500,
        wall_total_s=16.0,
        wall_harness_s=13.0,
        recall_accounting=_recall_accounting(
            returned_count=1,
            miss_count=1,
            degraded_count=0,
            missing_record_count=1,
            citations_made=2,
            returned_memory_ids=("m-3",),
            returned_memories_cited_count=1,
            placeholder_count=2,
            bound_placeholder_count=1,
            unbound_placeholder_count=1,
            bound_reply_count=1,
            single_citation_reply_count=0,
            multi_citation_reply_count=1,
        ),
    )
    _write_trial_record(
        store,
        trial_id="h-recur__r1__a1__no_memory",
        task_id="h-recur",
        task_sha256=tm["tasks"]["h-recur"]["task_sha256"],
        arm="no_memory",
        registration_sha256=reg_sha,
        total_tokens=None,  # Missing token count must stay None, never 0!
        input_tokens=None,
        output_tokens=None,
        wall_total_s=15.0,
        wall_harness_s=12.0,
    )

    # Pair 3: h-abstain -> memory made_no_recall (appropriate non-use!) & passes;
    # no_memory times out (non-ordinary failure category)
    _write_trial_record(
        store,
        trial_id="h-abstain__r1__a1__memory",
        task_id="h-abstain",
        task_sha256=tm["tasks"]["h-abstain"]["task_sha256"],
        arm="memory",
        registration_sha256=reg_sha,
        total_tokens=800,
        wall_total_s=9.0,
        wall_harness_s=7.0,
        recall_accounting=_recall_accounting(
            made_no_recall=True,
            citations_made=0,
            returned_memory_ids=(),
            returned_memories_cited_count=0,
            placeholder_count=0,
            bound_placeholder_count=0,
            unbound_placeholder_count=0,
            bound_reply_count=0,
            single_citation_reply_count=0,
        ),
    )
    _write_trial_record(
        store,
        trial_id="h-abstain__r1__a1__no_memory",
        task_id="h-abstain",
        task_sha256=tm["tasks"]["h-abstain"]["task_sha256"],
        arm="no_memory",
        registration_sha256=reg_sha,
        status="failed",
        failure_category="timeout",
        total_tokens=2000,
        wall_total_s=60.0,
        wall_harness_s=58.0,
    )

    # Pair 4: h-bug -> memory fails (confident wrong reply linked to harmful memory, arm_leaked!)
    # and degraded recall; no_memory passes
    _write_trial_record(
        store,
        trial_id="h-bug__r1__a1__memory",
        task_id="h-bug",
        task_sha256=tm["tasks"]["h-bug"]["task_sha256"],
        arm="memory",
        registration_sha256=reg_sha,
        total_tokens=1100,
        wall_total_s=11.0,
        wall_harness_s=9.0,
        recall_accounting=_recall_accounting(
            returned_count=1,
            degraded_count=1,
            citations_made=1,
            returned_memory_ids=("m-4",),
            returned_memories_cited_count=1,
            placeholder_count=1,
            bound_placeholder_count=1,
            unbound_placeholder_count=0,
            bound_reply_count=1,
            single_citation_reply_count=1,
        ),
    )
    _write_trial_record(
        store,
        trial_id="h-bug__r1__a1__no_memory",
        task_id="h-bug",
        task_sha256=tm["tasks"]["h-bug"]["task_sha256"],
        arm="no_memory",
        registration_sha256=reg_sha,
        total_tokens=900,
        wall_total_s=10.0,
        wall_harness_s=8.0,
    )

    # Grade all 8 trials (with canary note in grades)
    record_grade(
        exp_home,
        run_id,
        "h-exact__r1__a1__memory",
        met_checks=True,
        note=CANARY_GRADE_NOTE,
    )
    record_grade(
        exp_home,
        run_id,
        "h-exact__r1__a1__no_memory",
        met_checks=False,
        failure_category="ordinary_wrong_answer",
        confident_wrong_reply=True,
        note=CANARY_GRADE_NOTE,
    )
    record_grade(
        exp_home,
        run_id,
        "h-recur__r1__a1__memory",
        met_checks=True,
        repeated_earlier_error=False,
    )
    record_grade(
        exp_home,
        run_id,
        "h-recur__r1__a1__no_memory",
        met_checks=False,
        failure_category="ordinary_wrong_answer",
        confident_wrong_reply=False,
        repeated_earlier_error=True,
    )
    record_grade(
        exp_home,
        run_id,
        "h-abstain__r1__a1__memory",
        met_checks=True,
    )
    record_grade(
        exp_home,
        run_id,
        "h-abstain__r1__a1__no_memory",
        met_checks=False,
        failure_category="timeout",
        confident_wrong_reply=False,
    )
    record_grade(
        exp_home,
        run_id,
        "h-bug__r1__a1__memory",
        met_checks=False,
        failure_category="ordinary_wrong_answer",
        confident_wrong_reply=True,
        arm_leaked=True,
        note=CANARY_GRADE_NOTE,
    )
    record_grade(
        exp_home,
        run_id,
        "h-bug__r1__a1__no_memory",
        met_checks=True,
    )

    finalize_grades(exp_home, run_id)

    # Record post-grading memory-use attribution for the failed memory-arm trial
    record_attribution(
        exp_home,
        run_id,
        "h-bug__r1__a1__memory",
        harmful_memory_use=True,
        attempted_invalid_memory_use=False,
        confident_wrong_linked_to_memory=True,
        note=CANARY_ATTR_NOTE,
    )

    # Append a dated deviation
    append_deviation(
        exp_home,
        run_id,
        "Paused between pair 2 and pair 3 for laptop reboot.",
        date="2026-10-16T08:00:00Z",
        metadata={"kind": "schedule_pause"},
    )

    return {
        "exp_home": exp_home,
        "run_id": run_id,
        "store": store,
        "tm": tm,
        "reg_res": reg_res,
        "ms_res": ms_res,
    }


def test_report_primary_secondary_exploratory_and_integrity_sections(tmp_path: Path) -> None:
    fx = _build_rich_held_out_run(tmp_path)
    result = build_report(fx["exp_home"], fx["run_id"])
    assert isinstance(result, ReportResult)
    r = result.report
    md = result.markdown

    # Provenance & single-model scope limitation
    assert r["run_id"] == fx["run_id"]
    assert r["split"] == "held_out"
    assert r["includes_held_out"] is True
    assert r["stopping_status"]["stopped_by"] == "sample_size"
    assert r["grades_status"]["grades_final"] is True
    assert r["models"]["multi_model"] is False
    assert r["primary_endpoint"]["by_model"] == {}
    assert "local-model-a" in r["models"]["single_model_limitation"]
    assert "not an estimate for a weaker or stronger model" in md

    # Primary registered aggregate matches independent paired_success_summary exactly:
    # Pairs: h-abstain (T,F), h-bug (F,T), h-exact (T,F), h-recur (T,F) => memory 3/4, no_memory 1/4
    expected_agg = paired_success_summary(
        [
            BinaryPair(family="fam-3", memory=True, no_memory=False, task_id="h-abstain"),
            BinaryPair(family="fam-4", memory=False, no_memory=True, task_id="h-bug"),
            BinaryPair(family="fam-1", memory=True, no_memory=False, task_id="h-exact"),
            BinaryPair(family="fam-2", memory=True, no_memory=False, task_id="h-recur"),
        ],
        seed=20261126,
        n_resamples=200,
    )
    agg = r["primary_endpoint"]["registered_aggregate"]
    assert agg["exploratory"] is False
    assert agg["n_pairs"] == 4
    assert agg["memory_successes"] == 3
    assert agg["no_memory_successes"] == 1
    assert agg["difference"]["estimate"] == pytest.approx(expected_agg.difference.estimate)
    assert agg["difference"]["interval"]["low"] == pytest.approx(
        expected_agg.difference.interval.low  # type: ignore[union-attr]
    )
    assert agg["difference"]["interval"]["high"] == pytest.approx(
        expected_agg.difference.interval.high  # type: ignore[union-attr]
    )
    assert agg["exact_mcnemar"]["p_value"] == pytest.approx(expected_agg.exact_mcnemar.p_value)

    # Every stratum present; exact_value marked exploratory per registration
    by_stratum = r["primary_endpoint"]["by_stratum"]
    assert sorted(by_stratum) == ["abstention", "bugfix", "exact_value", "recurrence"]
    assert by_stratum["exact_value"]["exploratory"] is True
    assert by_stratum["exact_value"]["slice_label"] == "exploratory"
    assert by_stratum["bugfix"]["exploratory"] is False
    assert "Stratum: `exact_value` [EXPLORATORY]" in md

    # Exploratory slices explicitly labeled; recalled_pairs_only excludes h-abstain (made_no_recall)
    exp_recalled = r["exploratory_slices"]["recalled_pairs_only"]
    assert exp_recalled["exploratory"] is True
    assert exp_recalled["n_pairs"] == 3
    assert exp_recalled["memory_successes"] == 2
    assert exp_recalled["no_memory_successes"] == 1
    exp_no_leak = r["exploratory_slices"]["excluding_arm_leaked_pairs"]
    assert exp_no_leak["exploratory"] is True
    assert exp_no_leak["n_pairs"] == 3
    assert exp_no_leak["memory_successes"] == 3
    assert exp_no_leak["no_memory_successes"] == 0
    assert "## Exploratory Slices [EXPLORATORY]" in md

    # Secondary measures all carry denominators and intervals
    sec = r["secondary_measures"]
    assert sec["repeat_error_rate"]["memory_arm"]["numerator"] == 0
    assert sec["repeat_error_rate"]["memory_arm"]["denominator"] == 1
    assert sec["repeat_error_rate"]["memory_arm"]["wilson"] is not None
    assert sec["repeat_error_rate"]["no_memory_arm"]["numerator"] == 1
    assert sec["repeat_error_rate"]["no_memory_arm"]["denominator"] == 1

    assert sec["harmful_memory_use"]["combined"]["numerator"] == 1
    assert sec["harmful_memory_use"]["combined"]["denominator"] == 4
    assert sec["harmful_memory_use"]["combined"]["rate"]["interval"] is not None
    assert sec["harmful_memory_use"]["passing_trials_not_opened_in_attribution"] == 3

    cwr = sec["confident_wrong_reply"]
    # 3 memory-arm trials had declared/observed memory use (h-exact, h-recur, h-bug); 1 linked CWR
    assert cwr["memory_linked_among_memory_use"]["numerator"] == 1
    assert cwr["memory_linked_among_memory_use"]["denominator"] == 3
    assert cwr["memory_linked_among_memory_use"]["wilson"] is not None
    assert cwr["all_trials_memory_arm"]["numerator"] == 1
    assert cwr["all_trials_memory_arm"]["denominator"] == 4
    assert cwr["all_trials_no_memory_arm"]["numerator"] == 1
    assert cwr["all_trials_no_memory_arm"]["denominator"] == 4
    assert cwr["stated_failures_no_memory_arm"]["numerator"] == 2
    assert cwr["stated_failures_no_memory_arm"]["denominator"] == 4

    # Tokens preserve missing value (h-recur no_memory had None -> 1 missing pair, 3 complete)
    tok = sec["total_tokens"]["total_tokens"]
    assert tok["n_total_pairs"] == 4
    assert tok["n_pairs"] == 3
    assert tok["n_missing_pairs"] == 1
    assert tok["n_missing_no_memory"] == 1
    assert tok["difference_median"]["interval"] is not None
    assert tok["ratio_of_means"]["interval"] is not None
    assert "p90" in tok["difference_quantiles"]
    assert "p95" in tok["difference_quantiles"]

    # Recall & retrieval counts reported separately
    rr = sec["recall_and_retrieval"]
    assert rr["made_no_recall"]["numerator"] == 1
    assert rr["made_no_recall"]["denominator"] == 4
    assert rr["with_returned_memories"]["numerator"] == 3
    assert rr["with_miss"]["numerator"] == 1
    assert rr["with_degraded"]["numerator"] == 1
    assert rr["with_missing_record"]["numerator"] == 1

    # Citations
    cites = sec["citations"]
    assert cites["returned_memories_cited_rate"]["numerator"] == 3
    assert cites["returned_memories_cited_rate"]["denominator"] == 4
    assert cites["unbound_placeholder_rate"]["numerator"] == 1
    assert cites["unbound_placeholder_rate"]["denominator"] == 4
    assert cites["single_citation_reply_rate"]["numerator"] == 2
    assert cites["single_citation_reply_rate"]["denominator"] == 3

    # Abstention
    abst = sec["abstention"]
    assert abst["appropriate_non_use"]["numerator"] == 1
    assert abst["appropriate_non_use"]["denominator"] == 1
    assert abst["unnecessary_recall"]["numerator"] == 0
    assert abst["unnecessary_recall"]["denominator"] == 1

    # Evidence coverage (3 passing trials unattributed; 1 failing trial had no evidence fields)
    ec = sec["evidence_coverage"]
    assert ec["attribution_completeness"]["total_memory_trials"] == 4
    assert ec["attribution_completeness"]["attributed_trials"] == 1
    assert ec["attribution_completeness"]["unattributed_trials"] == 3
    assert ec["attribution_completeness"]["passing_not_opened_in_attribution"] == 3
    assert ec["attribution_completeness"]["passing_missing_evidence_in_memory_set"] == 3
    assert ec["attribution_completeness"]["passing_missing_evidence_retrieved"] == 3
    assert "--include-passed" in ec["attribution_completeness"]["note"]
    assert ec["evidence_availability"]["counts"] == {
        "in_active_memories": 0,
        "in_raw_events_only": 0,
        "none": 0,
        "missing": 4,
        "observed": 0,
        "evidence_present": 0,
        "total": 4,
    }
    assert ec["evidence_availability"]["ingestion_loss_rate"]["denominator"] == 0
    assert ec["evidence_availability"]["ingestion_loss_rate"]["rate"]["estimate"] is None
    assert ec["evidence_availability"]["ingestion_loss_rate"]["wilson"] is None
    assert ec["retrieval_coverage"]["overall"]["counts"]["missing"] == 4
    assert ec["retrieval_coverage"]["overall"]["full_coverage"]["rate"]["estimate"] is None
    assert ec["conditional_utilization"]["by_evidence_retrieved"]["yes"]["denominator"] == 0
    assert ec["conditional_utilization"]["by_evidence_retrieved"]["yes"]["rate"]["estimate"] is None
    assert ec["conditional_utilization"]["by_evidence_retrieved"]["missing"]["numerator"] == 3
    assert ec["conditional_utilization"]["by_evidence_retrieved"]["missing"]["denominator"] == 4
    assert ec["conditional_utilization"]["by_evidence_retrieved"]["missing"]["rate"][
        "estimate"
    ] == pytest.approx(0.75)
    assert "### Evidence Availability, Retrieval Coverage, and Conditional Utilization" in md
    assert "--include-passed" in md

    # Non-ordinary failure categories, arm-leaked trials, deviations, memory validity crossings
    fc = r["failure_categories"]
    assert fc["graded_non_ordinary_total"] == 1
    assert fc["graded_non_ordinary"]["timeout"]["total"] == 1
    assert fc["graded_non_ordinary"]["timeout"]["trials"][0]["trial_id"] == (
        "h-abstain__r1__a1__no_memory"
    )
    assert fc["graded_ordinary_wrong_answer"]["total"] == 3

    assert r["arm_leaked"]["total"] == 1
    assert r["arm_leaked"]["trials"][0]["trial_id"] == "h-bug__r1__a1__memory"

    assert r["deviations"]["count"] == 1
    assert "laptop reboot" in r["deviations"]["items"][0]["reason"]
    assert "laptop reboot" in md

    vc = r["memory_set"]["validity_changes"]
    assert vc["total_crossing"] == 3
    assert vc["starts_in_window"] == 1
    assert vc["ends_in_window"] == 2
    assert vc["non_terminal_crossing"] == 2
    assert "**3** total crossing" in md

    # Excluded task recorded with reason code
    assert r["task_population"]["excluded_tasks"] == [
        {"task_id": "h-excluded", "reason_code": "external_credentials_required"}
    ]


def test_report_privacy_ignores_task_files_determinism_and_cli(tmp_path: Path) -> None:
    fx = _build_rich_held_out_run(tmp_path)
    # Remove the tasks/ directory altogether to prove build_report never reads task text files.
    shutil.rmtree(fx["exp_home"] / "tasks")

    first = build_report(fx["exp_home"], fx["run_id"])
    second = build_report(fx["exp_home"], fx["run_id"])

    combined = first.markdown + "\n" + first.json_text
    canaries = [
        CANARY_TASK_REQUEST,
        CANARY_REQUIRED_BEHAVIOR,
        CANARY_HIDDEN_TEST,
        CANARY_CHECK_OUTPUT,
        CANARY_LAST_REPLY,
        CANARY_DIFF_TEXT,
        CANARY_TOOL_ARG,
        CANARY_FAILURE_DETAIL,
        CANARY_MEMORY_TEXT,
        CANARY_GRADE_NOTE,
        CANARY_ATTR_NOTE,
        str(fx["exp_home"]),  # No local filesystem paths leaked
    ]
    for canary in canaries:
        assert canary not in combined, f"private text leaked into report: {canary!r}"

    assert first.markdown.encode("utf-8") == second.markdown.encode("utf-8")
    assert first.json_text.encode("utf-8") == second.json_text.encode("utf-8")
    assert first.markdown_sha256 == second.markdown_sha256
    assert first.json_sha256 == second.json_sha256
    assert fx["store"].report_path.read_bytes() == first.markdown.encode("utf-8")
    assert fx["store"].report_json_path.read_bytes() == first.json_text.encode("utf-8")

    runner = CliRunner()
    md_1 = runner.invoke(
        cli_app,
        ["--home", str(fx["exp_home"]), "usefulness", "report", "--run-id", fx["run_id"]],
    )
    md_2 = runner.invoke(
        cli_app,
        ["--home", str(fx["exp_home"]), "usefulness", "report", "--run-id", fx["run_id"]],
    )
    assert md_1.exit_code == 0
    assert md_2.exit_code == 0
    assert md_1.stdout.encode("utf-8") == md_2.stdout.encode("utf-8")
    assert md_1.stdout == first.markdown

    js_1 = runner.invoke(
        cli_app,
        [
            "--home",
            str(fx["exp_home"]),
            "usefulness",
            "report",
            "--run-id",
            fx["run_id"],
            "--json",
            "--no-write",
        ],
    )
    assert js_1.exit_code == 0
    assert js_1.stdout == first.json_text
    assert json.loads(js_1.stdout)["run_id"] == fx["run_id"]


def test_report_multi_model_reports_each_model_and_refuses_missing_model(tmp_path: Path) -> None:
    source_home = _make_source_ledger_with_validity_crossings(tmp_path)
    exp_home = tmp_path / "exp-home"
    make_memory_set(
        source_home,
        exp_home,
        cutoff="2026-10-01T00:00:00Z",
        last_day="2026-10-31T23:59:59Z",
    )
    repo, commit = _make_git_repo(tmp_path)
    tasks_dir = exp_home / "tasks"
    _write_task(
        tasks_dir,
        "cal-01",
        repo=repo,
        commit=commit,
        work_done_at="2026-10-03T10:00:00Z",
        task_family="fam-cal",
        strata=["bugfix"],
    )
    _write_task(
        tasks_dir,
        "h-01",
        repo=repo,
        commit=commit,
        work_done_at="2026-10-12T10:00:00Z",
        task_family="fam-1",
        strata=["exact_value"],
    )
    _write_task(
        tasks_dir,
        "h-02",
        repo=repo,
        commit=commit,
        work_done_at="2026-10-14T10:00:00Z",
        task_family="fam-2",
        strata=["exact_value"],
    )
    run_id = "multi-model-run"
    store = UsefulnessRunStore(exp_home, run_id)
    tm = build_task_manifest(
        tasks_dir,
        cutoff="2026-10-01T00:00:00Z",
        calibration_ids=["cal-01"],
        held_out_ids=["h-01", "h-02"],
    )
    store.write_task_manifest(tm)
    spec = _registration_spec(
        sample_size=2,
        strata_rules={"bugfix": "bug", "exact_value": "exact"},
        models=[
            {"model": "model-alpha", "model_base_url": "http://127.0.0.1:11434"},
            {"model": "model-beta", "model_base_url": "http://127.0.0.1:11434"},
        ],
        pooling="equal-weight pooling across registered models plus per-model reporting",
        stop_at={"kind": "sample_size", "held_out_pairs": 4},
    )
    reg_res = freeze_registration(exp_home, run_id, spec, created_at="2026-10-10T00:00:00Z")
    reg_sha = reg_res.registration_sha256

    # First verify refusal when target_pairs is met by model-alpha alone while model-beta is absent.
    missing_run_id = "multi-model-missing-beta"
    missing_store = UsefulnessRunStore(exp_home, missing_run_id)
    missing_store.write_task_manifest(tm)
    missing_spec = _registration_spec(
        sample_size=2,
        strata_rules={"bugfix": "bug", "exact_value": "exact"},
        models=[
            {"model": "model-alpha", "model_base_url": "http://127.0.0.1:11434"},
            {"model": "model-beta", "model_base_url": "http://127.0.0.1:11434"},
        ],
        pooling="equal-weight pooling across registered models plus per-model reporting",
        stop_at={"kind": "sample_size", "held_out_pairs": 2},
    )
    missing_reg = freeze_registration(
        exp_home, missing_run_id, missing_spec, created_at="2026-10-10T00:00:00Z"
    )
    for tid in ("h-01", "h-02"):
        for arm in ("memory", "no_memory"):
            _write_trial_record(
                missing_store,
                trial_id=f"{tid}__alpha__{arm}",
                task_id=tid,
                task_sha256=tm["tasks"][tid]["task_sha256"],
                arm=arm,
                model="model-alpha",
                reasoning_effort=None,
                registration_sha256=missing_reg.registration_sha256,
                recall_accounting=_recall_accounting() if arm == "memory" else None,
            )
            record_grade(exp_home, missing_run_id, f"{tid}__alpha__{arm}", met_checks=True)
    finalize_grades(exp_home, missing_run_id)
    with pytest.raises(UsefulnessError, match="model-beta"):
        build_report(exp_home, missing_run_id, write=False)

    # Now populate both model-alpha and model-beta in the main run:
    # model-alpha gains +100pp, model-beta gains 0pp.
    for tid in ("h-01", "h-02"):
        for arm in ("memory", "no_memory"):
            _write_trial_record(
                store,
                trial_id=f"{tid}__alpha__{arm}",
                task_id=tid,
                task_sha256=tm["tasks"][tid]["task_sha256"],
                arm=arm,
                model="model-alpha",
                reasoning_effort=None,
                registration_sha256=reg_sha,
                recall_accounting=_recall_accounting() if arm == "memory" else None,
            )
    for tid in ("h-01", "h-02"):
        for arm in ("memory", "no_memory"):
            _write_trial_record(
                store,
                trial_id=f"{tid}__beta__{arm}",
                task_id=tid,
                task_sha256=tm["tasks"][tid]["task_sha256"],
                arm=arm,
                model="model-beta",
                reasoning_effort=None,
                registration_sha256=reg_sha,
                recall_accounting=_recall_accounting() if arm == "memory" else None,
            )

    for tid in ("h-01", "h-02"):
        record_grade(exp_home, run_id, f"{tid}__alpha__memory", met_checks=True)
        record_grade(
            exp_home,
            run_id,
            f"{tid}__alpha__no_memory",
            met_checks=False,
            failure_category="ordinary_wrong_answer",
        )
        record_grade(exp_home, run_id, f"{tid}__beta__memory", met_checks=True)
        record_grade(exp_home, run_id, f"{tid}__beta__no_memory", met_checks=True)
    finalize_grades(exp_home, run_id)

    result = build_report(exp_home, run_id)
    r = result.report
    assert r["models"]["multi_model"] is True
    assert r["models"]["single_model_limitation"] is None
    assert sorted(r["primary_endpoint"]["by_model"]) == ["model-alpha", "model-beta"]
    assert r["primary_endpoint"]["by_model"]["model-alpha"]["difference"]["estimate"] == (
        pytest.approx(1.0)
    )
    assert r["primary_endpoint"]["by_model"]["model-beta"]["difference"]["estimate"] == (
        pytest.approx(0.0)
    )
    assert r["primary_endpoint"]["registered_aggregate"]["difference"]["estimate"] == (
        pytest.approx(0.5)
    )
    assert "### By Model" in result.markdown
    assert "Model: `model-alpha`" in result.markdown
    assert "Model: `model-beta`" in result.markdown


def test_report_refuses_held_out_before_stop_or_final_grades_and_allows_calibration(
    tmp_path: Path,
) -> None:
    source_home = _make_source_ledger_with_validity_crossings(tmp_path)
    exp_home = tmp_path / "exp-home"
    make_memory_set(
        source_home,
        exp_home,
        cutoff="2026-10-01T00:00:00Z",
        last_day="2026-10-31T23:59:59Z",
    )
    repo, commit = _make_git_repo(tmp_path)
    tasks_dir = exp_home / "tasks"
    _write_task(
        tasks_dir,
        "cal-01",
        repo=repo,
        commit=commit,
        work_done_at="2026-10-03T10:00:00Z",
        task_family="fam-cal",
        strata=["bugfix"],
    )
    _write_task(
        tasks_dir,
        "h-01",
        repo=repo,
        commit=commit,
        work_done_at="2026-10-12T10:00:00Z",
        task_family="fam-h1",
        strata=["exact_value"],
    )
    _write_task(
        tasks_dir,
        "h-02",
        repo=repo,
        commit=commit,
        work_done_at="2026-10-14T10:00:00Z",
        task_family="fam-h2",
        strata=["exact_value"],
    )

    run_id = "gated-run"
    store = UsefulnessRunStore(exp_home, run_id)
    tm = build_task_manifest(
        tasks_dir,
        cutoff="2026-10-01T00:00:00Z",
        calibration_ids=["cal-01"],
        held_out_ids=["h-01", "h-02"],
    )
    store.write_task_manifest(tm)

    # Pre-freeze calibration trials can be reported via split="calibration"
    _write_trial_record(
        store,
        trial_id="cal-01__r1__a1__memory",
        task_id="cal-01",
        task_sha256=tm["tasks"]["cal-01"]["task_sha256"],
        arm="memory",
        recall_accounting=_recall_accounting(),
    )
    _write_trial_record(
        store,
        trial_id="cal-01__r1__a1__no_memory",
        task_id="cal-01",
        task_sha256=tm["tasks"]["cal-01"]["task_sha256"],
        arm="no_memory",
    )
    record_grade(exp_home, run_id, "cal-01__r1__a1__memory", met_checks=True)
    record_grade(
        exp_home,
        run_id,
        "cal-01__r1__a1__no_memory",
        met_checks=False,
        failure_category="ordinary_wrong_answer",
    )

    cal_report = build_report(
        exp_home,
        run_id,
        split="calibration",
        bootstrap_seed=9,
        bootstrap_resamples=100,
        write=False,
    )
    assert cal_report.report["split"] == "calibration"
    assert cal_report.report["includes_held_out"] is False
    assert cal_report.report["primary_endpoint"]["registered_aggregate"]["n_pairs"] == 1

    # Held-out refused before freeze
    with pytest.raises(UsefulnessError, match="registration"):
        build_report(exp_home, run_id, split="held_out", write=False)

    # Freeze registration and schedule 2 held-out pairs
    spec = _registration_spec(
        sample_size=2,
        strata_rules={"bugfix": "bug", "exact_value": "exact"},
    )
    reg_res = freeze_registration(exp_home, run_id, spec, created_at="2026-10-10T00:00:00Z")
    reg_sha = reg_res.registration_sha256
    create_run_schedule(exp_home, run_id, seed=5, split="held_out", repeats=1)

    # Run only 1 of 2 scheduled pairs -> still pending slots -> refused even if graded!
    _write_trial_record(
        store,
        trial_id="h-01__r1__a1__memory",
        task_id="h-01",
        task_sha256=tm["tasks"]["h-01"]["task_sha256"],
        arm="memory",
        registration_sha256=reg_sha,
        recall_accounting=_recall_accounting(),
    )
    _write_trial_record(
        store,
        trial_id="h-01__r1__a1__no_memory",
        task_id="h-01",
        task_sha256=tm["tasks"]["h-01"]["task_sha256"],
        arm="no_memory",
        registration_sha256=reg_sha,
    )
    record_grade(exp_home, run_id, "h-01__r1__a1__memory", met_checks=True)
    record_grade(exp_home, run_id, "h-01__r1__a1__no_memory", met_checks=True)

    # Refused because grades are not finalized yet
    with pytest.raises(UsefulnessError, match="final"):
        build_report(exp_home, run_id, split="held_out", write=False)

    # Even if grades were finalized early on only 1 pair, refused because schedule has pending slots
    finalize_grades(exp_home, run_id)
    with pytest.raises(UsefulnessError, match="pending trial"):
        build_report(exp_home, run_id, split="held_out", write=False)

    # Run second pair after grades-final.json was already written -> refused as ungraded finished
    _write_trial_record(
        store,
        trial_id="h-02__r1__a1__memory",
        task_id="h-02",
        task_sha256=tm["tasks"]["h-02"]["task_sha256"],
        arm="memory",
        registration_sha256=reg_sha,
        recall_accounting=_recall_accounting(),
    )
    _write_trial_record(
        store,
        trial_id="h-02__r1__a1__no_memory",
        task_id="h-02",
        task_sha256=tm["tasks"]["h-02"]["task_sha256"],
        arm="no_memory",
        registration_sha256=reg_sha,
    )
    with pytest.raises(UsefulnessError, match=r"not covered by grades-final\.json"):
        build_report(exp_home, run_id, split="held_out", write=False)


def test_report_allows_safety_stop_and_resource_budget_stop_with_interrupted_trial(
    tmp_path: Path,
) -> None:
    source_home = _make_source_ledger_with_validity_crossings(tmp_path)
    exp_home = tmp_path / "exp-home"
    make_memory_set(
        source_home,
        exp_home,
        cutoff="2026-10-01T00:00:00Z",
        last_day="2026-10-31T23:59:59Z",
    )
    repo, commit = _make_git_repo(tmp_path)
    tasks_dir = exp_home / "tasks"
    _write_task(
        tasks_dir,
        "cal-01",
        repo=repo,
        commit=commit,
        work_done_at="2026-10-03T10:00:00Z",
        task_family="fam-cal",
        strata=["bugfix"],
    )
    _write_task(
        tasks_dir,
        "h-01",
        repo=repo,
        commit=commit,
        work_done_at="2026-10-12T10:00:00Z",
        task_family="fam-1",
        strata=["exact_value"],
    )
    _write_task(
        tasks_dir,
        "h-02",
        repo=repo,
        commit=commit,
        work_done_at="2026-10-14T10:00:00Z",
        task_family="fam-2",
        strata=["exact_value"],
    )

    # --- Case 1: Safety stop halts run after 1 harmful use (even with pending slots + interrupted)
    run_safe = "safety-stop-run"
    store = UsefulnessRunStore(exp_home, run_safe)
    tm = build_task_manifest(
        tasks_dir,
        cutoff="2026-10-01T00:00:00Z",
        calibration_ids=["cal-01"],
        held_out_ids=["h-01", "h-02"],
    )
    store.write_task_manifest(tm)
    spec = _registration_spec(
        sample_size=2,
        strata_rules={"bugfix": "bug", "exact_value": "exact"},
        safety_stop_harmful_uses=1,
    )
    reg_res = freeze_registration(exp_home, run_safe, spec, created_at="2026-10-10T00:00:00Z")
    create_run_schedule(exp_home, run_safe, seed=3, split="held_out", repeats=1)

    _write_trial_record(
        store,
        trial_id="h-01__r1__a1__memory",
        task_id="h-01",
        task_sha256=tm["tasks"]["h-01"]["task_sha256"],
        arm="memory",
        registration_sha256=reg_res.registration_sha256,
        recall_accounting=_recall_accounting(),
    )
    # Partner arm hard-interrupted before writing record.json (marker has no model field)
    write_once_json(
        store.trials_dir / "h-01__r1__a1__no_memory" / "interrupted.json",
        {
            "schema_version": 1,
            "recorded_at": "2026-10-15T12:05:00Z",
            "run_id": run_safe,
            "pair_id": "h-01__r1",
            "task_id": "h-01",
            "repeat_index": 0,
            "attempt": 1,
            "arm": "no_memory",
            "trial_id": "h-01__r1__a1__no_memory",
            "status": "interrupted",
            "failure_category": "interrupted",
            "reason": "process killed",
        },
    )
    record_grade(
        exp_home,
        run_safe,
        "h-01__r1__a1__memory",
        met_checks=False,
        failure_category="ordinary_wrong_answer",
    )
    finalize_grades(exp_home, run_safe)
    record_attribution(
        exp_home,
        run_safe,
        "h-01__r1__a1__memory",
        harmful_memory_use=True,
        attempted_invalid_memory_use=False,
        confident_wrong_linked_to_memory=False,
    )

    safe_report = build_report(exp_home, run_safe, split="held_out")
    assert safe_report.report["stopping_status"]["stopped_by"] == "safety_stop"
    # Interrupted partner inherited local-model-a (no phantom "unknown" model) and counted missing
    assert safe_report.report["models"]["observed"] == ["local-model-a"]
    assert safe_report.report["primary_endpoint"]["registered_aggregate"]["n_missing_pairs"] == 1
    assert (
        safe_report.report["failure_categories"]["execution_failures"]["interrupted"]["total"] == 1
    )

    # --- Case 2: Resource budget stop halts run before schedule finishes ---
    run_budget = "budget-stop-run"
    store_b = UsefulnessRunStore(exp_home, run_budget)
    store_b.write_task_manifest(tm)
    spec_b = _registration_spec(
        sample_size=2,
        strata_rules={"bugfix": "bug", "exact_value": "exact"},
        stop_at={"kind": "budget", "max_total_tokens": 5000},
        safety_stop_harmful_uses=5,
    )
    reg_b = freeze_registration(exp_home, run_budget, spec_b, created_at="2026-10-10T00:00:00Z")
    create_run_schedule(exp_home, run_budget, seed=3, split="held_out", repeats=1)
    _write_trial_record(
        store_b,
        trial_id="h-01__r1__a1__memory",
        task_id="h-01",
        task_sha256=tm["tasks"]["h-01"]["task_sha256"],
        arm="memory",
        registration_sha256=reg_b.registration_sha256,
        total_tokens=3000,
        recall_accounting=_recall_accounting(),
    )
    _write_trial_record(
        store_b,
        trial_id="h-01__r1__a1__no_memory",
        task_id="h-01",
        task_sha256=tm["tasks"]["h-01"]["task_sha256"],
        arm="no_memory",
        registration_sha256=reg_b.registration_sha256,
        total_tokens=2500,
    )
    record_grade(exp_home, run_budget, "h-01__r1__a1__memory", met_checks=True)
    record_grade(exp_home, run_budget, "h-01__r1__a1__no_memory", met_checks=True)
    finalize_grades(exp_home, run_budget)

    budget_report = build_report(exp_home, run_budget, split="held_out")
    assert budget_report.report["stopping_status"]["stopped_by"] == "resource_budget"


def test_report_resolves_retried_pairs_and_refuses_bootstrap_override(tmp_path: Path) -> None:
    source_home = _make_source_ledger_with_validity_crossings(tmp_path)
    exp_home = tmp_path / "exp-home"
    make_memory_set(
        source_home,
        exp_home,
        cutoff="2026-10-01T00:00:00Z",
        last_day="2026-10-31T23:59:59Z",
    )
    repo, commit = _make_git_repo(tmp_path)
    tasks_dir = exp_home / "tasks"
    _write_task(
        tasks_dir,
        "cal-01",
        repo=repo,
        commit=commit,
        work_done_at="2026-10-03T10:00:00Z",
        task_family="fam-cal",
        strata=["bugfix"],
    )
    _write_task(
        tasks_dir,
        "h-01",
        repo=repo,
        commit=commit,
        work_done_at="2026-10-12T10:00:00Z",
        task_family="fam-1",
        strata=["exact_value"],
    )
    run_id = "retry-run"
    store = UsefulnessRunStore(exp_home, run_id)
    tm = build_task_manifest(
        tasks_dir,
        cutoff="2026-10-01T00:00:00Z",
        calibration_ids=["cal-01"],
        held_out_ids=["h-01"],
    )
    store.write_task_manifest(tm)
    spec = _registration_spec(
        sample_size=1,
        strata_rules={"bugfix": "bug", "exact_value": "exact"},
        bootstrap_seed=777,
        bootstrap_resamples=150,
    )
    reg_res = freeze_registration(exp_home, run_id, spec, created_at="2026-10-10T00:00:00Z")
    reg_sha = reg_res.registration_sha256
    create_run_schedule(
        exp_home,
        run_id,
        seed=1,
        split="held_out",
        repeats=1,
        retry_rule=RetryRule(max_pair_retries=1, retryable_failure_categories=("tool_outage",)),
    )

    # Attempt 1: memory hit tool_outage, no_memory completed
    _write_trial_record(
        store,
        trial_id="h-01__r1__a1__memory",
        task_id="h-01",
        task_sha256=tm["tasks"]["h-01"]["task_sha256"],
        arm="memory",
        registration_sha256=reg_sha,
        status="failed",
        failure_category="tool_outage",
        total_tokens=400,
        wall_total_s=5.0,
        recall_accounting=_recall_accounting(made_no_recall=True, citations_made=0),
    )
    _write_trial_record(
        store,
        trial_id="h-01__r1__a1__no_memory",
        task_id="h-01",
        task_sha256=tm["tasks"]["h-01"]["task_sha256"],
        arm="no_memory",
        registration_sha256=reg_sha,
        total_tokens=900,
        wall_total_s=8.0,
    )
    # Attempt 2: both arms completed cleanly
    _write_trial_record(
        store,
        trial_id="h-01__r1__a2__memory",
        task_id="h-01",
        task_sha256=tm["tasks"]["h-01"]["task_sha256"],
        arm="memory",
        registration_sha256=reg_sha,
        total_tokens=1100,
        wall_total_s=12.0,
        recall_accounting=_recall_accounting(),
    )
    _write_trial_record(
        store,
        trial_id="h-01__r1__a2__no_memory",
        task_id="h-01",
        task_sha256=tm["tasks"]["h-01"]["task_sha256"],
        arm="no_memory",
        registration_sha256=reg_sha,
        total_tokens=1000,
        wall_total_s=10.0,
    )

    # Grade all 4 trials (including attempt 1)
    record_grade(
        exp_home,
        run_id,
        "h-01__r1__a1__memory",
        met_checks=False,
        failure_category="tool_outage",
    )
    record_grade(exp_home, run_id, "h-01__r1__a1__no_memory", met_checks=True)
    record_grade(exp_home, run_id, "h-01__r1__a2__memory", met_checks=True)
    record_grade(
        exp_home,
        run_id,
        "h-01__r1__a2__no_memory",
        met_checks=False,
        failure_category="ordinary_wrong_answer",
    )
    finalize_grades(exp_home, run_id)

    # Cannot override registered bootstrap_seed or bootstrap_resamples on held-out
    with pytest.raises(UsefulnessError, match="bootstrap_seed"):
        build_report(exp_home, run_id, bootstrap_seed=999, write=False)
    with pytest.raises(UsefulnessError, match="bootstrap_resamples"):
        build_report(exp_home, run_id, bootstrap_resamples=500, write=False)

    res = build_report(exp_home, run_id)
    r = res.report
    # Resolved primary endpoint uses attempt 2 (1 pair, memory=True, no_memory=False)
    agg = r["primary_endpoint"]["registered_aggregate"]
    assert agg["n_pairs"] == 1
    assert agg["memory_successes"] == 1
    assert agg["no_memory_successes"] == 0
    assert r["task_population"]["superseded_retry_trials"] == 2
    # Attempt 1 tool_outage still listed in non-ordinary failure categories & retry time accounted
    assert r["failure_categories"]["graded_non_ordinary"]["tool_outage"]["total"] == 1
    assert r["secondary_measures"]["latency"]["retry_time_s"]["total_s"] == pytest.approx(13.0)
    assert "total_tokens_including_retries" in r["secondary_measures"]["total_tokens"]
    assert "total_s_including_retries" in r["secondary_measures"]["latency"]
    assert sha256_file(store.report_path) == res.markdown_sha256
    assert sha256_file(store.report_json_path) == res.json_sha256


def test_report_evidence_coverage_hand_worked_metrics_and_determinism(tmp_path: Path) -> None:
    """Hand-worked MEM-47 ingestion loss, coverage, utilization, and determinism checks."""
    source_home = _make_source_ledger_with_validity_crossings(tmp_path)
    exp_home = tmp_path / "exp-home"
    make_memory_set(
        source_home,
        exp_home,
        cutoff="2026-10-01T00:00:00Z",
        last_day="2026-10-31T23:59:59Z",
    )
    repo, commit = _make_git_repo(tmp_path)
    tasks_dir = exp_home / "tasks"
    _write_task(
        tasks_dir,
        "cal-01",
        repo=repo,
        commit=commit,
        work_done_at="2026-10-03T10:00:00Z",
        task_family="fam-cal",
        strata=["bugfix"],
    )

    # 6 held-out tasks across 6 distinct families so exact hand-worked rates are transparent:
    # t1 (PASS): in_active_memories, yes         (covered & utilized)
    # t2 (PASS): in_active_memories, partial     (partial coverage & utilized)
    # t3 (FAIL): in_active_memories, yes         (covered, reader utilization failure)
    # t4 (FAIL): in_active_memories, no          (retrieval coverage miss)
    # t5 (FAIL): in_raw_events_only, no          (write-time ingestion loss)
    # t6 (PASS): none, None                      (no needed evidence in memory set; unset retrieval)
    cases: list[tuple[str, str, bool, str | None, str | None]] = [
        ("h-01", "fam-1", True, "in_active_memories", "yes"),
        ("h-02", "fam-2", True, "in_active_memories", "partial"),
        ("h-03", "fam-3", False, "in_active_memories", "yes"),
        ("h-04", "fam-4", False, "in_active_memories", "no"),
        ("h-05", "fam-5", False, "in_raw_events_only", "no"),
        ("h-06", "fam-6", True, "none", None),
    ]
    for idx, (tid, fam, _passed, _in_set, _ret) in enumerate(cases, 1):
        _write_task(
            tasks_dir,
            tid,
            repo=repo,
            commit=commit,
            work_done_at=f"2026-10-1{idx}T10:00:00Z",
            task_family=fam,
            strata=["exact_value"],
        )

    run_id = "mem47-coverage-run"
    store = UsefulnessRunStore(exp_home, run_id)
    tm = build_task_manifest(
        tasks_dir,
        cutoff="2026-10-01T00:00:00Z",
        calibration_ids=["cal-01"],
        held_out_ids=[c[0] for c in cases],
    )
    store.write_task_manifest(tm)
    spec = _registration_spec(
        sample_size=len(cases),
        strata_rules={"bugfix": "bug", "exact_value": "exact"},
        bootstrap_seed=4747,
        bootstrap_resamples=200,
    )
    reg_res = freeze_registration(exp_home, run_id, spec, created_at="2026-10-10T00:00:00Z")
    reg_sha = reg_res.registration_sha256
    create_run_schedule(exp_home, run_id, seed=47, split="held_out", repeats=1)

    for tid, _fam, passed, _in_set, _ret in cases:
        for arm in ("memory", "no_memory"):
            _write_trial_record(
                store,
                trial_id=f"{tid}__r1__a1__{arm}",
                task_id=tid,
                task_sha256=tm["tasks"][tid]["task_sha256"],
                arm=arm,
                registration_sha256=reg_sha,
                recall_accounting=_recall_accounting() if arm == "memory" else None,
            )
        if passed:
            record_grade(exp_home, run_id, f"{tid}__r1__a1__memory", met_checks=True)
        else:
            record_grade(
                exp_home,
                run_id,
                f"{tid}__r1__a1__memory",
                met_checks=False,
                failure_category="ordinary_wrong_answer",
            )
        record_grade(
            exp_home,
            run_id,
            f"{tid}__r1__a1__no_memory",
            met_checks=False,
            failure_category="ordinary_wrong_answer",
        )

    finalize_grades(exp_home, run_id)
    for tid, _fam, _passed, in_set, ret in cases:
        record_attribution(
            exp_home,
            run_id,
            f"{tid}__r1__a1__memory",
            harmful_memory_use=False,
            evidence_in_memory_set=in_set,
            evidence_retrieved=ret,
            note=CANARY_ATTR_NOTE,
        )

    # Remove tasks/ so build_report proves it never touches task text or notes
    shutil.rmtree(tasks_dir)

    first = build_report(exp_home, run_id)
    second = build_report(exp_home, run_id)
    assert first.markdown.encode("utf-8") == second.markdown.encode("utf-8")
    assert first.json_text.encode("utf-8") == second.json_text.encode("utf-8")
    assert first.markdown_sha256 == second.markdown_sha256
    assert first.json_sha256 == second.json_sha256
    assert CANARY_ATTR_NOTE not in (first.markdown + first.json_text)

    ec = first.report["secondary_measures"]["evidence_coverage"]

    # Completeness
    comp = ec["attribution_completeness"]
    assert comp["total_memory_trials"] == 6
    assert comp["attributed_trials"] == 6
    assert comp["unattributed_trials"] == 0
    assert comp["passing_memory_trials"] == 3
    assert comp["passing_not_opened_in_attribution"] == 0
    assert comp["passing_missing_evidence_in_memory_set"] == 0
    assert comp["passing_missing_evidence_retrieved"] == 1  # h-06 had evidence_retrieved=None

    # Evidence availability & write-time ingestion loss
    ea = ec["evidence_availability"]
    assert ea["counts"] == {
        "in_active_memories": 4,
        "in_raw_events_only": 1,
        "none": 1,
        "missing": 0,
        "observed": 6,
        "evidence_present": 5,
        "total": 6,
    }
    assert ea["rates"]["in_active_memories"]["numerator"] == 4
    assert ea["rates"]["in_active_memories"]["denominator"] == 6
    assert ea["rates"]["in_active_memories"]["rate"]["estimate"] == pytest.approx(4 / 6)
    assert ea["rates"]["in_raw_events_only"]["rate"]["estimate"] == pytest.approx(1 / 6)
    assert ea["rates"]["none"]["rate"]["estimate"] == pytest.approx(1 / 6)
    assert ea["rates"]["evidence_present"]["rate"]["estimate"] == pytest.approx(5 / 6)
    # Ingestion loss = 1 / (4 + 1) = 0.2
    assert ea["ingestion_loss_rate"]["numerator"] == 1
    assert ea["ingestion_loss_rate"]["denominator"] == 5
    assert ea["ingestion_loss_rate"]["rate"]["estimate"] == pytest.approx(1 / 5)
    assert ea["ingestion_loss_rate"]["wilson"] is not None

    # Retrieval coverage
    rcov = ec["retrieval_coverage"]
    # Overall: yes=2, partial=1, no=2, missing=1 (h-06), observed=5
    assert rcov["overall"]["counts"] == {
        "yes": 2,
        "partial": 1,
        "no": 2,
        "missing": 1,
        "observed": 5,
        "total": 6,
    }
    assert rcov["overall"]["full_coverage"]["numerator"] == 2
    assert rcov["overall"]["full_coverage"]["denominator"] == 5
    assert rcov["overall"]["full_coverage"]["n_missing"] == 1
    assert rcov["overall"]["full_coverage"]["rate"]["estimate"] == pytest.approx(2 / 5)
    assert rcov["overall"]["any_coverage"]["rate"]["estimate"] == pytest.approx(3 / 5)
    assert rcov["overall"]["partial_coverage"]["rate"]["estimate"] == pytest.approx(1 / 5)
    assert rcov["overall"]["miss_rate"]["rate"]["estimate"] == pytest.approx(2 / 5)

    # Given evidence existed in memory set (h-01..h-05): yes=2, partial=1, no=2, missing=0
    pres = rcov["given_evidence_in_memory_set"]
    assert pres["counts"] == {
        "yes": 2,
        "partial": 1,
        "no": 2,
        "missing": 0,
        "observed": 5,
        "total": 5,
    }
    assert pres["full_coverage"]["rate"]["estimate"] == pytest.approx(2 / 5)
    assert pres["any_coverage"]["rate"]["estimate"] == pytest.approx(3 / 5)
    assert pres["miss_rate"]["rate"]["estimate"] == pytest.approx(2 / 5)

    # Given evidence in active memories (h-01..h-04): yes=2, partial=1, no=1, missing=0
    act = rcov["given_in_active_memories"]
    assert act["counts"] == {
        "yes": 2,
        "partial": 1,
        "no": 1,
        "missing": 0,
        "observed": 4,
        "total": 4,
    }
    assert act["full_coverage"]["numerator"] == 2
    assert act["full_coverage"]["denominator"] == 4
    assert act["full_coverage"]["rate"]["estimate"] == pytest.approx(0.5)
    assert act["any_coverage"]["numerator"] == 3
    assert act["any_coverage"]["denominator"] == 4
    assert act["any_coverage"]["rate"]["estimate"] == pytest.approx(0.75)
    assert act["partial_coverage"]["rate"]["estimate"] == pytest.approx(0.25)
    assert act["miss_rate"]["rate"]["estimate"] == pytest.approx(0.25)

    # Conditional utilization (pass rate conditioned on evidence_retrieved / availability)
    by_ret = ec["conditional_utilization"]["by_evidence_retrieved"]
    assert by_ret["yes"]["numerator"] == 1
    assert by_ret["yes"]["denominator"] == 2
    assert by_ret["yes"]["rate"]["estimate"] == pytest.approx(0.5)
    assert by_ret["partial"]["numerator"] == 1
    assert by_ret["partial"]["denominator"] == 1
    assert by_ret["partial"]["rate"]["estimate"] == pytest.approx(1.0)
    assert by_ret["no"]["numerator"] == 0
    assert by_ret["no"]["denominator"] == 2
    assert by_ret["no"]["rate"]["estimate"] == pytest.approx(0.0)
    assert by_ret["missing"]["numerator"] == 1
    assert by_ret["missing"]["denominator"] == 1
    assert by_ret["missing"]["rate"]["estimate"] == pytest.approx(1.0)

    by_set = ec["conditional_utilization"]["by_evidence_in_memory_set"]
    assert by_set["in_active_memories"]["numerator"] == 2
    assert by_set["in_active_memories"]["denominator"] == 4
    assert by_set["in_active_memories"]["rate"]["estimate"] == pytest.approx(0.5)
    assert by_set["in_raw_events_only"]["numerator"] == 0
    assert by_set["in_raw_events_only"]["denominator"] == 1
    assert by_set["in_raw_events_only"]["rate"]["estimate"] == pytest.approx(0.0)
    assert by_set["none"]["numerator"] == 1
    assert by_set["none"]["denominator"] == 1
    assert by_set["none"]["rate"]["estimate"] == pytest.approx(1.0)
    assert by_set["missing"]["numerator"] == 0
    assert by_set["missing"]["denominator"] == 0
    assert by_set["missing"]["rate"]["estimate"] is None

    # Markdown renders the section and key metrics
    md = first.markdown
    assert "### Evidence Availability, Retrieval Coverage, and Conditional Utilization" in md
    assert "Write-time ingestion loss (raw events only given evidence present)" in md
    assert "Conditional pass rate (evidence_retrieved = yes)" in md


def test_report_multi_arm_comparator_arms_pairwise_contrasts_and_legacy_backcompat(
    tmp_path: Path,
) -> None:
    """Multi-arm reports emit per-arm summaries and contrasts; legacy 2-arm stays unchanged."""
    # 1. Legacy 2-arm run preserves exact legacy schema (no multi-arm keys or section).
    legacy_fx = _build_rich_held_out_run(tmp_path / "legacy", run_id="legacy-two-arm")
    legacy_res = build_report(legacy_fx["exp_home"], legacy_fx["run_id"], write=False)
    assert "arms" not in legacy_res.report
    assert "pairwise_contrasts" not in legacy_res.report
    assert "by_arm" not in legacy_res.report["arm_leaked"]
    assert "by_arm" not in legacy_res.report["failure_categories"]["graded_ordinary_wrong_answer"]
    assert "## Comparator Arms and Pairwise Contrasts" not in legacy_res.markdown

    # 2. Full held-out 4-arm run over the same immutable memory set.
    multi_root = tmp_path / "multi"
    multi_root.mkdir(parents=True)
    repo, commit = _make_git_repo(multi_root)
    source_home = _make_source_ledger_with_validity_crossings(multi_root)
    exp_home = multi_root / "exp-home"
    make_memory_set(
        source_home,
        exp_home,
        cutoff="2026-10-01T00:00:00Z",
        last_day="2026-10-31T23:59:59Z",
    )
    tasks_dir = exp_home / "tasks"
    tasks_dir.mkdir(parents=True)
    run_id = "multi-arm-held-out"

    _write_task(
        tasks_dir,
        "cal-1",
        repo=repo,
        commit=commit,
        work_done_at="2026-10-03T10:00:00Z",
        task_family="fam-cal",
        strata=["general"],
    )
    _write_task(
        tasks_dir,
        "h-t1",
        repo=repo,
        commit=commit,
        work_done_at="2026-10-12T10:00:00Z",
        task_family="fam-1",
        strata=["general"],
    )
    _write_task(
        tasks_dir,
        "h-t2",
        repo=repo,
        commit=commit,
        work_done_at="2026-10-13T10:00:00Z",
        task_family="fam-2",
        strata=["exact_value"],
    )
    _write_task(
        tasks_dir,
        "h-t3",
        repo=repo,
        commit=commit,
        work_done_at="2026-10-14T10:00:00Z",
        task_family="fam-3",
        strata=["general"],
    )

    store = UsefulnessRunStore(exp_home, run_id)
    manifest = build_task_manifest(
        tasks_dir,
        cutoff="2026-10-01T00:00:00Z",
        calibration_ids=["cal-1"],
        held_out_ids=["h-t1", "h-t2", "h-t3"],
    )
    store.write_task_manifest(manifest)
    arms = ("no_memory", "memory", "raw_event_rag", "hybrid_layered")
    spec = _registration_spec(
        sample_size=3,
        strata_rules={"general": "general tasks", "exact_value": "exact value tasks"},
        bootstrap_seed=20261126,
        bootstrap_resamples=100,
    )
    spec["arms"] = build_arms_section(arms)
    reg = freeze_registration(exp_home, run_id, spec, created_at="2026-10-10T00:00:00Z")
    create_run_schedule(exp_home, run_id, seed=17, split="held_out")

    # Outcomes across 3 held-out tasks (h-t1, h-t2, h-t3):
    #   no_memory:      F, F, T  (1/3)
    #   memory:         T, F, T  (2/3)
    #   raw_event_rag:  F, T, T  (2/3)
    #   hybrid_layered: T, T, T  (3/3)
    outcomes = {
        "h-t1": {
            "no_memory": (False, 1000, 10.0),
            "memory": (True, 1100, 11.0),
            "raw_event_rag": (False, 1300, 13.0),
            "hybrid_layered": (True, 1200, 12.0),
        },
        "h-t2": {
            "no_memory": (False, 2000, 20.0),
            "memory": (False, 2100, 21.0),
            "raw_event_rag": (True, 2300, 23.0),
            "hybrid_layered": (True, 2200, 22.0),
        },
        "h-t3": {
            "no_memory": (True, 1500, 15.0),
            "memory": (True, 1600, 16.0),
            "raw_event_rag": (True, 1800, 18.0),
            "hybrid_layered": (True, 1700, 17.0),
        },
    }

    def _arm_accounting(arm: str) -> dict[str, Any] | None:
        if arm == "no_memory":
            return None
        ra = _recall_accounting(
            returned_count=1,
            returned_memory_ids=("m-1",) if arm != "raw_event_rag" else (),
            returned_memories_cited_count=1 if arm != "raw_event_rag" else 0,
            citations_made=1,
        )
        if arm in ("raw_event_rag", "hybrid_layered"):
            ra["citations"]["returned_event_ids"] = ["e-1", "e-2"]
            ra["citations"]["cited_event_ids"] = ["e-1"]
            ra["citations"]["returned_events_cited_count"] = 1
            ra["citations"]["returned_events_cited_ids"] = ["e-1"]
            ra["citations"]["context_event_links"] = 1
        return ra

    # Write all trials except one hybrid_layered trial first to verify the stop gate refuses.
    for tid, arm_map in outcomes.items():
        tsha = manifest["tasks"][tid]["task_sha256"]
        for arm, (_, tok, wall) in arm_map.items():
            if tid == "h-t3" and arm == "hybrid_layered":
                continue
            _write_trial_record(
                store,
                trial_id=f"{tid}__r1__a1__{arm}",
                task_id=tid,
                task_sha256=tsha,
                arm=arm,
                registration_sha256=reg.registration_sha256,
                total_tokens=tok,
                wall_total_s=wall,
                wall_harness_s=wall - 1.0,
                recall_accounting=_arm_accounting(arm),
            )
            passed = outcomes[tid][arm][0]
            record_grade(
                exp_home,
                run_id,
                f"{tid}__r1__a1__{arm}",
                met_checks=passed,
                failure_category=None if passed else "ordinary_wrong_answer",
                tasks_dir=tasks_dir,
            )

    # Before finalize-grades, build_report refuses because grades are not final yet.
    with pytest.raises(UsefulnessError, match="finalize-grades"):
        build_report(exp_home, run_id, write=False)

    # Dedicated unscheduled multi-arm sub-run finalized with 11/12 trials (missing one
    # hybrid_layered arm on h-t3) must be refused specifically by the half-pair stop gate.
    incomplete_run_id = "multi-arm-incomplete-half-pair"
    incomplete_store = UsefulnessRunStore(exp_home, incomplete_run_id)
    incomplete_store.write_task_manifest(manifest)
    incomplete_reg = freeze_registration(
        exp_home, incomplete_run_id, spec, created_at="2026-10-10T00:00:00Z"
    )
    for tid, arm_map in outcomes.items():
        tsha = manifest["tasks"][tid]["task_sha256"]
        for arm, (passed, tok, wall) in arm_map.items():
            if tid == "h-t3" and arm == "hybrid_layered":
                continue
            _write_trial_record(
                incomplete_store,
                trial_id=f"{tid}__r1__a1__{arm}",
                task_id=tid,
                task_sha256=tsha,
                arm=arm,
                registration_sha256=incomplete_reg.registration_sha256,
                total_tokens=tok,
                wall_total_s=wall,
                wall_harness_s=wall - 1.0,
                recall_accounting=_arm_accounting(arm),
            )
            record_grade(
                exp_home,
                incomplete_run_id,
                f"{tid}__r1__a1__{arm}",
                met_checks=passed,
                failure_category=None if passed else "ordinary_wrong_answer",
                tasks_dir=tasks_dir,
            )
    finalize_grades(exp_home, incomplete_run_id, tasks_dir=tasks_dir)
    with pytest.raises(UsefulnessError, match="missing one arm"):
        build_report(exp_home, incomplete_run_id, write=False)

    # Finish the final hybrid_layered trial, grade, finalize, and attribute a raw_event_rag failure.
    _write_trial_record(
        store,
        trial_id="h-t3__r1__a1__hybrid_layered",
        task_id="h-t3",
        task_sha256=manifest["tasks"]["h-t3"]["task_sha256"],
        arm="hybrid_layered",
        registration_sha256=reg.registration_sha256,
        total_tokens=1700,
        wall_total_s=17.0,
        wall_harness_s=16.0,
        recall_accounting=_arm_accounting("hybrid_layered"),
    )
    record_grade(
        exp_home,
        run_id,
        "h-t3__r1__a1__hybrid_layered",
        met_checks=True,
        tasks_dir=tasks_dir,
    )
    finalize_grades(exp_home, run_id, tasks_dir=tasks_dir)
    record_attribution(
        exp_home,
        run_id,
        "h-t1__r1__a1__raw_event_rag",
        harmful_memory_use=False,
        evidence_in_memory_set="in_active_memories",
        evidence_retrieved="no",
        note=CANARY_ATTR_NOTE,
        tasks_dir=tasks_dir,
    )

    first = build_report(exp_home, run_id, write=True)
    second = build_report(exp_home, run_id, write=False)
    assert first.json_text == second.json_text
    assert first.markdown == second.markdown

    # Privacy check: no canary text leaks anywhere.
    for canary in (
        CANARY_TASK_REQUEST,
        CANARY_REQUIRED_BEHAVIOR,
        CANARY_HIDDEN_TEST,
        CANARY_CHECK_OUTPUT,
        CANARY_LAST_REPLY,
        CANARY_DIFF_TEXT,
        CANARY_TOOL_ARG,
        CANARY_MEMORY_TEXT,
        CANARY_ATTR_NOTE,
    ):
        assert canary not in first.json_text
        assert canary not in first.markdown

    rep = first.report
    assert rep["arms"]["order"] == list(arms)
    by_arm = rep["arms"]["by_arm"]
    assert by_arm["no_memory"]["pass_rate"]["numerator"] == 1
    assert by_arm["memory"]["pass_rate"]["numerator"] == 2
    assert by_arm["raw_event_rag"]["pass_rate"]["numerator"] == 2
    assert by_arm["hybrid_layered"]["pass_rate"]["numerator"] == 3

    # Verify event citation accounting flows into multi-arm per-arm citations.
    rag_cites = by_arm["raw_event_rag"]["citations"]["counts"]
    assert rag_cites["returned_events_total"] == 6
    assert rag_cites["returned_events_cited_count"] == 3
    assert rag_cites["returned_memories_total"] == 0

    hyb_cites = by_arm["hybrid_layered"]["citations"]["counts"]
    assert hyb_cites["returned_memories_total"] == 3
    assert hyb_cites["returned_memories_cited_count"] == 3
    assert hyb_cites["returned_events_total"] == 6
    assert hyb_cites["returned_events_cited_count"] == 3

    # Verify all 6 pairwise contrasts (4 choose 2) with hand-worked differences.
    agg_contrasts = rep["pairwise_contrasts"]["primary_endpoint"]["registered_aggregate"]
    assert len(agg_contrasts) == 6
    by_cid = {c["contrast_id"]: c for c in agg_contrasts}
    assert by_cid["hybrid_layered_vs_no_memory"]["difference"]["estimate"] == pytest.approx(
        2.0 / 3.0
    )
    assert by_cid["raw_event_rag_vs_no_memory"]["difference"]["estimate"] == pytest.approx(
        1.0 / 3.0
    )
    assert by_cid["memory_vs_raw_event_rag"]["difference"]["estimate"] == pytest.approx(0.0)
    assert by_cid["memory_vs_raw_event_rag"]["exact_mcnemar"]["treatment_only"] == 1
    assert by_cid["memory_vs_raw_event_rag"]["exact_mcnemar"]["reference_only"] == 1
    assert by_cid["raw_event_rag_vs_hybrid_layered"]["difference"]["estimate"] == pytest.approx(
        -1.0 / 3.0
    )

    # Verify numeric token contrasts match hand-worked diffs: raw_event_rag - no_memory = +300.
    tok_by_cid = {c["contrast_id"]: c for c in rep["pairwise_contrasts"]["tokens"]["total_tokens"]}
    assert tok_by_cid["raw_event_rag_vs_no_memory"]["difference_mean"]["estimate"] == pytest.approx(
        300.0
    )
    assert tok_by_cid["hybrid_layered_vs_no_memory"]["difference_mean"][
        "estimate"
    ] == pytest.approx(200.0)

    # Markdown renders multi-arm section cleanly.
    assert "## Comparator Arms and Pairwise Contrasts" in first.markdown
    assert "### Per-Arm Summary" in first.markdown
    assert "### Pairwise Success Contrasts (Aggregate)" in first.markdown
    assert "`raw_event_rag` vs `no_memory`" in first.markdown
    assert "`hybrid_layered` vs `no_memory`" in first.markdown


def test_report_resource_budget_stops_and_stop_gate_refusals(tmp_path: Path) -> None:
    """Resource budgets allow held-out reports; short runs and mismatched schedules refuse."""
    source_home = _make_source_ledger_with_validity_crossings(tmp_path)
    exp_home = tmp_path / "exp-home"
    make_memory_set(
        source_home,
        exp_home,
        cutoff="2026-10-01T00:00:00Z",
        last_day="2026-10-31T23:59:59Z",
    )
    repo, commit = _make_git_repo(tmp_path)
    tasks_dir = exp_home / "tasks"
    _write_task(
        tasks_dir,
        "cal-1",
        repo=repo,
        commit=commit,
        work_done_at="2026-10-03T10:00:00Z",
        task_family="fam-cal",
        strata=["general"],
    )
    _write_task(
        tasks_dir,
        "h-1",
        repo=repo,
        commit=commit,
        work_done_at="2026-10-12T10:00:00Z",
        task_family="fam-1",
        strata=["general"],
    )
    _write_task(
        tasks_dir,
        "h-2",
        repo=repo,
        commit=commit,
        work_done_at="2026-10-13T10:00:00Z",
        task_family="fam-2",
        strata=["general"],
    )
    tm = build_task_manifest(
        tasks_dir,
        cutoff="2026-10-01T00:00:00Z",
        calibration_ids=["cal-1"],
        held_out_ids=["h-1", "h-2"],
    )

    def _seed_one_pair_run(
        run_id: str,
        *,
        stop_at: dict[str, Any],
        wall_total_s: float = 12.0,
        factory_credits: float = 0.05,
    ) -> tuple[UsefulnessRunStore, str]:
        store = UsefulnessRunStore(exp_home, run_id)
        store.write_task_manifest(tm)
        spec = _registration_spec(
            sample_size=4,
            strata_rules={"general": "general", "exact_value": "exact value"},
            stop_at=stop_at,
        )
        reg = freeze_registration(exp_home, run_id, spec, created_at="2026-10-10T00:00:00Z")
        for arm in ("memory", "no_memory"):
            tid = f"h-1__r1__a1__{arm}"
            _write_trial_record(
                store,
                trial_id=tid,
                task_id="h-1",
                task_sha256=tm["tasks"]["h-1"]["task_sha256"],
                arm=arm,
                registration_sha256=reg.registration_sha256,
                wall_total_s=wall_total_s,
                factory_credits=factory_credits,
                recall_accounting=_recall_accounting() if arm == "memory" else None,
            )
            record_grade(exp_home, run_id, tid, met_checks=True)
        finalize_grades(exp_home, run_id)
        return store, reg.registration_sha256

    # 1. Wall-time budget reached -> resource_budget stop accepted.
    _seed_one_pair_run(
        "budget-wall",
        stop_at={"kind": "resource_budget", "held_out_pairs": 4, "max_wall_time_s": 20.0},
        wall_total_s=15.0,
    )
    wall_res = build_report(exp_home, "budget-wall", write=False)
    assert wall_res.report["stopping_status"]["stopped_by"] == "resource_budget"
    assert "total_wall_time_s" in wall_res.report["stopping_status"]["detail"]

    # 2. Factory-credits budget reached -> resource_budget stop accepted.
    _seed_one_pair_run(
        "budget-credits",
        stop_at={"kind": "resource_budget", "held_out_pairs": 4, "max_factory_credits": 0.08},
        factory_credits=0.05,
    )
    cred_res = build_report(exp_home, "budget-credits", write=False)
    assert cred_res.report["stopping_status"]["stopped_by"] == "resource_budget"
    assert "total_factory_credits" in cred_res.report["stopping_status"]["detail"]

    # 3. Max-trials budget reached -> resource_budget stop accepted.
    _seed_one_pair_run(
        "budget-trials",
        stop_at={"kind": "resource_budget", "held_out_pairs": 4, "max_trials": 2},
    )
    trials_res = build_report(exp_home, "budget-trials", write=False)
    assert trials_res.report["stopping_status"]["stopped_by"] == "resource_budget"
    assert "trial count" in trials_res.report["stopping_status"]["detail"]

    # 4. Unscheduled run with fewer complete pairs than registered target_pairs refuses.
    _seed_one_pair_run(
        "short-pairs",
        stop_at={"kind": "sample_size", "held_out_pairs": 4},
    )
    with pytest.raises(UsefulnessError, match="1 of 4 registered held-out pair"):
        build_report(exp_home, "short-pairs", write=False)

    # 5. Schedule task_manifest_sha256 mismatch against registration.json refuses.
    sched_manifest_store, _ = _seed_one_pair_run(
        "sched-manifest-mismatch",
        stop_at={"kind": "sample_size", "held_out_pairs": 1},
    )
    create_run_schedule(exp_home, "sched-manifest-mismatch", seed=1, split="held_out")
    sched_doc = json.loads(sched_manifest_store.schedule_path.read_text(encoding="utf-8"))
    sched_doc["task_manifest_sha256"] = "0" * 64
    sched_manifest_store.schedule_path.write_text(
        json.dumps(sched_doc, indent=2) + "\n", encoding="utf-8"
    )
    with pytest.raises(UsefulnessError, match="task_manifest_sha256"):
        build_report(exp_home, "sched-manifest-mismatch", write=False)

    # 6. Schedule arms mismatch against registration.json refuses.
    sched_arms_store, _ = _seed_one_pair_run(
        "sched-arms-mismatch",
        stop_at={"kind": "sample_size", "held_out_pairs": 1},
    )
    create_run_schedule(exp_home, "sched-arms-mismatch", seed=1, split="held_out")
    arms_doc = json.loads(sched_arms_store.schedule_path.read_text(encoding="utf-8"))
    arms_doc["arms"] = ["no_memory", "raw_event_rag"]
    for pair in arms_doc["pairs"]:
        pair["arm_order"] = ["no_memory", "raw_event_rag"]
    sched_arms_store.schedule_path.write_text(
        json.dumps(arms_doc, indent=2) + "\n", encoding="utf-8"
    )
    with pytest.raises(UsefulnessError, match=r"schedule\.json arms .* do not match"):
        build_report(exp_home, "sched-arms-mismatch", write=False)


def test_report_drift_refusals_and_legacy_or_invalid_attributions(tmp_path: Path) -> None:
    """Held-out reports refuse live manifest/registration drift and handle legacy/invalid rows."""
    fx = _build_rich_held_out_run(tmp_path, run_id="drift-check")
    exp_home: Path = fx["exp_home"]
    run_id: str = fx["run_id"]
    store: UsefulnessRunStore = fx["store"]

    # Baseline report builds cleanly before tampering.
    assert build_report(exp_home, run_id, write=False).report["run_id"] == run_id

    # 1. Held-out trial record registration_sha256 drift (graded & finalized on the mismatched
    #    record so the grade hash passes and report.py's registration_sha256 check fires).
    bad_reg_run = "drift-bad-trial-reg"
    bad_store = UsefulnessRunStore(exp_home, bad_reg_run)
    tm = store.read_task_manifest()
    bad_store.write_task_manifest(tm)
    first_held_tid = tm["split"]["held_out"][0]
    bad_spec = _registration_spec(
        sample_size=1,
        strata_rules=dict(store.read_registration()["task_manifest"]["strata_rules"]),
        stop_at={"kind": "sample_size", "held_out_pairs": 1},
    )
    bad_reg = freeze_registration(
        exp_home, bad_reg_run, bad_spec, created_at="2026-10-10T00:00:00Z"
    )
    for arm in ("memory", "no_memory"):
        tid = f"{first_held_tid}__r1__a1__{arm}"
        _write_trial_record(
            bad_store,
            trial_id=tid,
            task_id=first_held_tid,
            task_sha256=tm["tasks"][first_held_tid]["task_sha256"],
            arm=arm,
            registration_sha256=("f" * 64) if arm == "memory" else bad_reg.registration_sha256,
            recall_accounting=_recall_accounting() if arm == "memory" else None,
        )
        record_grade(exp_home, bad_reg_run, tid, met_checks=True)
    finalize_grades(exp_home, bad_reg_run)
    with pytest.raises(UsefulnessError, match="registration_sha256"):
        build_report(exp_home, bad_reg_run, write=False)

    # 2. Live task-manifest.json SHA drift vs registration.json.
    orig_tm_bytes = store.task_manifest_path.read_bytes()
    store.task_manifest_path.write_bytes(orig_tm_bytes + b"\n")
    try:
        with pytest.raises(UsefulnessError, match=r"task-manifest\.json SHA-256"):
            build_report(exp_home, run_id, write=False)
    finally:
        store.task_manifest_path.write_bytes(orig_tm_bytes)

    # 3. Live memory-set/manifest.json memory_set_sha256 drift, file SHA drift, and missing file.
    ms_path = exp_home / "memory-set" / "manifest.json"
    orig_ms_bytes = ms_path.read_bytes()
    tampered_ms = json.loads(orig_ms_bytes.decode("utf-8"))
    tampered_ms["memory_set_sha256"] = "a" * 64
    ms_path.write_text(json.dumps(tampered_ms, indent=2) + "\n", encoding="utf-8")
    try:
        with pytest.raises(UsefulnessError, match="memory_set_sha256 does not match"):
            build_report(exp_home, run_id, write=False)
    finally:
        ms_path.write_bytes(orig_ms_bytes)

    ms_path.write_bytes(orig_ms_bytes + b"\n")
    try:
        with pytest.raises(UsefulnessError, match=r"memory-set/manifest\.json SHA-256"):
            build_report(exp_home, run_id, write=False)
    finally:
        ms_path.write_bytes(orig_ms_bytes)

    ms_path.unlink()
    try:
        with pytest.raises(UsefulnessError, match="memory-set manifest missing"):
            build_report(exp_home, run_id, write=False)
    finally:
        ms_path.write_bytes(orig_ms_bytes)

    # 4. Legacy attributions omitting evidence fields keep None; invalid values fail closed.
    final_sha = store.grades_final_sha256()
    final_grades = store.read_grades_final()["final_grades"]
    tid = "h-exact__r1__a1__memory"
    legacy_row = {
        "schema_version": 1,
        "attribution_id": "attr-legacy-report",
        "revision": 1,
        "supersedes_attribution_id": None,
        "run_id": run_id,
        "trial_id": tid,
        "task_id": "h-exact",
        "arm": "memory",
        "grades_final_sha256": final_sha,
        "grade_id": final_grades[tid]["grade_id"],
        "grade_revision": final_grades[tid]["revision"],
        "harmful_memory_use": False,
        "attempted_invalid_memory_use": False,
        "confident_wrong_linked_to_memory": False,
        "note": CANARY_ATTR_NOTE,
        "attributed_at": "2026-10-16T01:00:00Z",
    }
    store.append_attribution(legacy_row)

    res = build_report(exp_home, run_id, write=False)
    ec = res.report["secondary_measures"]["evidence_coverage"]
    assert ec["attribution_completeness"]["attributed_trials"] == 2
    assert ec["attribution_completeness"]["passing_not_opened_in_attribution"] == 2
    assert ec["attribution_completeness"]["passing_missing_evidence_in_memory_set"] == 3
    assert ec["evidence_availability"]["counts"]["missing"] == 4
    assert ec["evidence_availability"]["counts"]["none"] == 0
    assert ec["retrieval_coverage"]["overall"]["counts"]["missing"] == 4
    assert ec["retrieval_coverage"]["overall"]["counts"]["no"] == 0

    bad_row = dict(legacy_row)
    bad_row["attribution_id"] = "attr-invalid-report"
    bad_row["revision"] = 2
    bad_row["evidence_retrieved"] = "almost"
    store.append_attribution(bad_row)
    with pytest.raises(UsefulnessError, match="invalid evidence_retrieved"):
        build_report(exp_home, run_id, write=False)


def test_report_multi_arm_same_model_multiple_reasoning_efforts_and_per_model_contrasts(
    tmp_path: Path,
) -> None:
    """Same model at two reasoning_effort levels gets distinct keys and per-model contrasts."""
    source_home = _make_source_ledger_with_validity_crossings(tmp_path)
    exp_home = tmp_path / "exp-home"
    make_memory_set(
        source_home,
        exp_home,
        cutoff="2026-10-01T00:00:00Z",
        last_day="2026-10-31T23:59:59Z",
    )
    repo, commit = _make_git_repo(tmp_path)
    tasks_dir = exp_home / "tasks"
    _write_task(
        tasks_dir,
        "cal-1",
        repo=repo,
        commit=commit,
        work_done_at="2026-10-03T10:00:00Z",
        task_family="fam-cal",
        strata=["general"],
    )
    _write_task(
        tasks_dir,
        "h-1",
        repo=repo,
        commit=commit,
        work_done_at="2026-10-12T10:00:00Z",
        task_family="fam-1",
        strata=["general"],
    )
    _write_task(
        tasks_dir,
        "h-2",
        repo=repo,
        commit=commit,
        work_done_at="2026-10-13T10:00:00Z",
        task_family="fam-2",
        strata=["general"],
    )
    tm = build_task_manifest(
        tasks_dir,
        cutoff="2026-10-01T00:00:00Z",
        calibration_ids=["cal-1"],
        held_out_ids=["h-1", "h-2"],
    )

    run_id = "multi-effort-multi-arm"
    store = UsefulnessRunStore(exp_home, run_id)
    store.write_task_manifest(tm)
    arms = ("no_memory", "memory", "raw_event_rag")
    spec = _registration_spec(
        sample_size=4,
        strata_rules={"general": "general", "exact_value": "exact value"},
        models=[
            {
                "model": "shared-model",
                "reasoning_effort": "low",
                "model_base_url": "http://127.0.0.1:11434",
            },
            {
                "model": "shared-model",
                "reasoning_effort": "high",
                "model_base_url": "http://127.0.0.1:11434",
            },
        ],
        pooling="equal-weight pooling across reasoning effort settings",
        stop_at={"kind": "sample_size", "held_out_pairs": 4},
        bootstrap_resamples=100,
    )
    spec["arms"] = build_arms_section(arms)
    reg = freeze_registration(exp_home, run_id, spec, created_at="2026-10-10T00:00:00Z")

    # Populate all 3 arms for both reasoning_effort settings on h-1 and h-2.
    # low:  no_memory F,F; memory T,T (+1.0); raw_event_rag T,F (+0.5)
    # high: no_memory T,F; memory T,T (+0.5); raw_event_rag T,T (+0.5)
    outcomes = {
        "low": {
            "h-1": {"no_memory": False, "memory": True, "raw_event_rag": True},
            "h-2": {"no_memory": False, "memory": True, "raw_event_rag": False},
        },
        "high": {
            "h-1": {"no_memory": True, "memory": True, "raw_event_rag": True},
            "h-2": {"no_memory": False, "memory": True, "raw_event_rag": True},
        },
    }
    for effort, by_task in outcomes.items():
        for tid, by_arm in by_task.items():
            for arm, passed in by_arm.items():
                trial_id = f"{tid}__{effort}__{arm}"
                _write_trial_record(
                    store,
                    trial_id=trial_id,
                    task_id=tid,
                    task_sha256=tm["tasks"][tid]["task_sha256"],
                    arm=arm,
                    model="shared-model",
                    reasoning_effort=effort,
                    registration_sha256=reg.registration_sha256,
                    recall_accounting=_recall_accounting() if arm != "no_memory" else None,
                )
                record_grade(
                    exp_home,
                    run_id,
                    trial_id,
                    met_checks=passed,
                    failure_category=None if passed else "ordinary_wrong_answer",
                )
    finalize_grades(exp_home, run_id)

    res = build_report(exp_home, run_id, write=False)
    low_key = "shared-model (reasoning_effort=low)"
    high_key = "shared-model (reasoning_effort=high)"

    by_model_primary = res.report["primary_endpoint"]["by_model"]
    assert sorted(by_model_primary) == sorted([low_key, high_key])
    assert by_model_primary[low_key]["difference"]["estimate"] == pytest.approx(1.0)
    assert by_model_primary[high_key]["difference"]["estimate"] == pytest.approx(0.5)

    by_model_contrasts = res.report["pairwise_contrasts"]["primary_endpoint"]["by_model"]
    assert sorted(by_model_contrasts) == sorted([low_key, high_key])
    low_map = {c["contrast_id"]: c for c in by_model_contrasts[low_key]}
    high_map = {c["contrast_id"]: c for c in by_model_contrasts[high_key]}
    assert low_map["raw_event_rag_vs_no_memory"]["difference"]["estimate"] == pytest.approx(0.5)
    assert high_map["raw_event_rag_vs_no_memory"]["difference"]["estimate"] == pytest.approx(0.5)
    assert low_map["memory_vs_raw_event_rag"]["difference"]["estimate"] == pytest.approx(0.5)
    assert high_map["memory_vs_raw_event_rag"]["difference"]["estimate"] == pytest.approx(0.0)

    assert "### Pairwise Success Contrasts by Model" in res.markdown
    assert f"`{low_key}`: `memory` vs `no_memory`" in res.markdown
    assert f"`{high_key}`: `raw_event_rag` vs `no_memory`" in res.markdown
