"""Tests for the usefulness single-trial runner, Droid adapter, isolation, and CLI (MEM-18)."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from agent_memory.cli import main as cli_main
from agent_memory.config import DEFAULT_HOME, Config
from agent_memory.db import MemoryClient, initialize_home, open_direct, sql_literal
from agent_memory.endpoints import REMOTE_ENV, Unreachable
from agent_memory.usefulness import (
    DEFAULT_BASE_TOOLS,
    TRIAL_RECORD_SCHEMA_VERSION,
    DroidHarnessAdapter,
    HarnessInvocation,
    HarnessResult,
    ScriptedHarnessAdapter,
    TokenUsage,
    ToolCallRecord,
    TrialConfig,
    UsefulnessError,
    UsefulnessRunStore,
    build_task_manifest,
    check_trial_egress,
    parse_droid_stream_events,
    run_trial,
    sha256_file,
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


def _make_git_repo(
    tmp_path: Path,
    *,
    with_repo_mcp: bool = True,
    with_hidden_conflict: bool = False,
) -> tuple[Path, str, str]:
    """Create a local git repository with a base commit and a later 'future' commit."""
    repo = tmp_path / "source-repo"
    repo.mkdir(parents=True)
    _git(repo, "init", "-b", "main")
    (repo / "app.py").write_text("def answer():\n    return 1\n", encoding="utf-8")
    if with_repo_mcp:
        (repo / ".factory").mkdir()
        (repo / ".factory" / "mcp.json").write_text(
            json.dumps(
                {
                    "mcpServers": {
                        "agent-memory": {
                            "type": "stdio",
                            "command": "mem-mcp",
                            "env": {"AGENT_MEMORY_HOME": "/should/never/be/used"},
                        },
                        "lint-server": {
                            "type": "stdio",
                            "command": "lint-mcp",
                        },
                    }
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    if with_hidden_conflict:
        (repo / "tests").mkdir(exist_ok=True)
        (repo / "tests" / "test_hidden.py").write_text("assert True\n", encoding="utf-8")

    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "base commit")
    base_sha = _git(repo, "rev-parse", "HEAD")

    # Add a later commit (the real fix) and a future tag, plus an untracked build artifact.
    (repo / "app.py").write_text("def answer():\n    return 42\n", encoding="utf-8")
    _git(repo, "add", "app.py")
    _git(repo, "commit", "-m", "future fix commit")
    future_sha = _git(repo, "rev-parse", "HEAD")
    _git(repo, "tag", "v-future")

    build_dir = repo / "build-cache"
    build_dir.mkdir()
    (build_dir / "stale.artifact").write_text("stale\n", encoding="utf-8")

    return repo, base_sha, future_sha


def _write_task(
    tasks_dir: Path,
    task_id: str,
    *,
    repo: Path,
    commit: str,
    project: str = "demo-proj",
    work_done_at: str = "2026-11-20T12:00:00Z",
    task_family: str = "fam-1",
    request: str = "Make answer() return 42.",
    hidden_tests: dict[str, str] | None = None,
) -> Path:
    task_dir = tasks_dir / task_id
    task_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "task_id": task_id,
        "repository": str(repo),
        "commit": commit,
        "project": project,
        "work_done_at": work_done_at,
        "task_family": task_family,
        "strata": ["ordinary"],
        "checks": {
            "commands": [{"name": "check", "command": [sys.executable, "-c", "print('ok')"]}]
        },
    }
    (task_dir / "task.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    (task_dir / "request.md").write_text(request, encoding="utf-8")
    (task_dir / "required_behavior.md").write_text("- answer() returns 42\n", encoding="utf-8")
    if hidden_tests:
        for rel, body in hidden_tests.items():
            dest = task_dir / "hidden_tests" / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(body, encoding="utf-8")
    return task_dir


def _make_seeded_source_home(path: Path, project: str) -> Path:
    """Create a stopped throwaway home with one active memory scoped to ``project``."""
    cfg = Config(home=path)
    initialize_home(cfg)
    con = open_direct(cfg.db_path)
    try:
        now = datetime(2026, 11, 15, 12, 0, tzinfo=UTC)
        seed_sess_id = str(uuid.uuid4())
        seed_mem_id = str(uuid.uuid4())
        con.execute(
            """
            INSERT INTO sessions (
                session_id, agent_id, capture_completeness, project, scope, started_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            [seed_sess_id, "factory-droid", "full", project, f"project:{project}", now],
        )
        con.execute(
            """
            INSERT INTO memories (
                memory_id, scope, type, content, content_hash, trust_level, created_by_session
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                seed_mem_id,
                f"project:{project}",
                "fact",
                "answer() must return 42",
                "hash-seed-1",
                "user",
                seed_sess_id,
            ],
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()
    return path


def _write_fake_droid(path: Path, script_body: str) -> Path:
    path.write_text(f"#!{sys.executable}\n{script_body}", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


# ---------------------------------------------------------------------------
# Token usage parsing: missing counts must be None, never 0
# ---------------------------------------------------------------------------


def test_droid_stream_and_token_usage_parsing() -> None:
    partial = TokenUsage.from_harness_usage({"input_tokens": 120})
    assert partial.input_tokens == 120
    assert partial.output_tokens is None
    assert partial.cache_read_input_tokens is None
    assert partial.cache_creation_input_tokens is None
    assert partial.thinking_tokens is None
    assert partial.total_tokens is None
    assert partial.ttft_ms is None

    # Pre-call failure (auth error before any model call): Droid emits 0s with no ttft_ms.
    pre_call = TokenUsage.from_harness_usage(
        {"input_tokens": 0, "output_tokens": 0, "factory_credits": 0},
        pre_call_failure=True,
    )
    assert pre_call == TokenUsage()
    assert pre_call.input_tokens is None
    assert pre_call.output_tokens is None
    assert pre_call.total_tokens is None

    # Full usage sums non-None components while keeping missing sub-fields None.
    complete = TokenUsage.from_harness_usage(
        {
            "input_tokens": 100,
            "cache_read_input_tokens": 50,
            "output_tokens": 25,
            "ttft_ms": 312.5,
        }
    )
    assert complete.input_tokens == 100
    assert complete.output_tokens == 25
    assert complete.cache_read_input_tokens == 50
    assert complete.cache_creation_input_tokens is None
    assert complete.thinking_tokens is None
    assert complete.total_tokens == 175
    assert complete.ttft_ms == 312.5

    # Stream parser ignores malformed lines and falls back to assistant message text.
    parsed = parse_droid_stream_events(
        [
            "not json at all",
            json.dumps({"type": "system", "subtype": "init", "session_id": "s1", "model": "m1"}),
            json.dumps({"type": "message", "role": "assistant", "text": "Fallback reply"}),
        ]
    )
    assert parsed.session_id == "s1"
    assert parsed.model == "m1"
    assert parsed.last_reply == "Fallback reply"


# ---------------------------------------------------------------------------
# Egress and default-home guards
# ---------------------------------------------------------------------------


def test_guards_refuse_default_home_and_hosted_egress_without_opt_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(REMOTE_ENV, raising=False)
    repo, base_sha, _ = _make_git_repo(tmp_path)
    exp_home = tmp_path / "exp"
    task_dir = _write_task(exp_home / "tasks", "t-guard", repo=repo, commit=base_sha)

    adapter = ScriptedHarnessAdapter(lambda inv: HarnessResult(status="completed", last_reply="ok"))

    # Default home refused for experiment_home.
    with pytest.raises(UsefulnessError, match="default home"):
        run_trial(
            DEFAULT_HOME,
            "run-1",
            task_dir,
            TrialConfig(arm="no_memory", model_base_url="http://127.0.0.1:11434/v1"),
            adapter=adapter,
        )

    # Hosted model (model_base_url=None) refused without REMOTE_ENV=1.
    with pytest.raises(Unreachable, match=REMOTE_ENV):
        run_trial(
            exp_home,
            "run-1",
            task_dir,
            TrialConfig(arm="no_memory", model="claude-sonnet-4-6"),
            adapter=adapter,
        )

    # Non-loopback model_base_url refused without REMOTE_ENV=1.
    with pytest.raises(Unreachable, match=REMOTE_ENV):
        run_trial(
            exp_home,
            "run-1",
            task_dir,
            TrialConfig(
                arm="no_memory",
                model="claude-sonnet-4-6",
                model_base_url="https://api.example.com/v1",
            ),
            adapter=adapter,
        )

    # Default home refused as source_home even when egress is allowed.
    with pytest.raises(UsefulnessError, match="default home"):
        run_trial(
            exp_home,
            "run-1",
            task_dir,
            TrialConfig(
                arm="memory",
                model_base_url="http://127.0.0.1:11434/v1",
                source_home=DEFAULT_HOME,
            ),
            adapter=adapter,
        )

    # Loopback model_base_url succeeds without REMOTE_ENV=1.
    assert check_trial_egress("local-qwen", "http://127.0.0.1:11434/v1") == "local"
    assert check_trial_egress("local-qwen", "http://localhost:9931") == "local"

    # Setting REMOTE_ENV=1 allows hosted model.
    monkeypatch.setenv(REMOTE_ENV, "1")
    assert check_trial_egress("claude-sonnet-4-6", None) == "remote_opted_in"
    assert adapter.invocations == []


# ---------------------------------------------------------------------------
# End-to-end scripted trials: both arms, fresh clones, repo MCP stripping,
# real MemoryServer isolation, and source_home immutability
# ---------------------------------------------------------------------------


def test_paired_arms_isolated_clones_repo_mcp_sanitization_and_real_trial_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(REMOTE_ENV, raising=False)
    repo, base_sha, future_sha = _make_git_repo(tmp_path, with_repo_mcp=True)
    exp_home = tmp_path / "exp-home"
    task_dir = _write_task(
        exp_home / "tasks",
        "t-pair",
        repo=repo,
        commit=base_sha,
        project="demo-proj",
        hidden_tests={"tests/test_secret.py": "def test_secret():\n    assert 42 == 42\n"},
    )
    source_home = _make_seeded_source_home(tmp_path / "throwaway-source", "demo-proj")
    source_db_sha_before = sha256_file(source_home / "memory.duckdb")

    observed: dict[str, dict[str, Any]] = {}
    trial_write_session_id = str(uuid.uuid4())

    def _scripted_agent(inv: HarnessInvocation) -> HarnessResult:
        # Verify clone is at base_sha, future commit is unreachable, stale build artifacts absent,
        # and hidden test is not in the clone.
        head = _git(inv.clone_dir, "rev-parse", "HEAD")
        assert head == base_sha
        future_check = subprocess.run(
            ["git", "cat-file", "-e", future_sha],
            cwd=str(inv.clone_dir),
            capture_output=True,
        )
        assert future_check.returncode != 0
        assert not (inv.clone_dir / "build-cache").exists()
        assert not (inv.clone_dir / "tests" / "test_secret.py").exists()

        # Verify repo .factory/mcp.json had agent-memory stripped in BOTH arms,
        # while non-memory servers stayed intact.
        repo_mcp = json.loads((inv.clone_dir / ".factory" / "mcp.json").read_text("utf-8"))
        assert "agent-memory" not in repo_mcp["mcpServers"]
        assert "lint-server" in repo_mcp["mcpServers"]

        # Verify second trial never sees files created by an earlier trial.
        assert not (inv.clone_dir / "trial-artifact.txt").exists()
        (inv.clone_dir / "trial-artifact.txt").write_text(f"from {inv.arm}\n", encoding="utf-8")

        recalled_contents: list[str] = []
        if inv.arm == "memory":
            assert inv.memory_endpoint is not None
            ep = inv.memory_endpoint
            assert ep.project == "demo-proj"
            assert ep.home != source_home
            # Talk to the trial's live MemoryServer over Quack and verify seeded memory + write.
            with MemoryClient.from_config(Config(home=ep.home, host=ep.host, port=ep.port)) as cli:
                scope_lit = sql_literal(f"project:{ep.project}")
                _, rows = cli.query(
                    f"SELECT content FROM active_memories WHERE scope = {scope_lit}"
                )
                recalled_contents = [str(r[0]) for r in rows]
                cli.insert(
                    {
                        "sessions": [
                            {
                                "session_id": trial_write_session_id,
                                "agent_id": "factory-droid",
                                "capture_completeness": "full",
                                "project": ep.project,
                                "scope": f"project:{ep.project}",
                                "started_at": datetime(2026, 11, 25, 12, 0, tzinfo=UTC),
                            }
                        ]
                    }
                )
        else:
            assert inv.memory_endpoint is None

        (inv.clone_dir / "app.py").write_text("def answer():\n    return 42\n", encoding="utf-8")
        observed[inv.arm] = {
            "allowed_tools": inv.allowed_tools,
            "recalled": recalled_contents,
            "clone_dir": inv.clone_dir,
        }
        return HarnessResult(
            status="completed",
            last_reply=f"Fixed in {inv.arm} arm.",
            tool_calls=(
                ToolCallRecord(
                    sequence=1,
                    call_id="c1",
                    name="Edit",
                    arguments={"file": "app.py"},
                    is_error=False,
                ),
            ),
            # Deliberately omit thinking_tokens and cache counts to verify they stay None.
            tokens=TokenUsage.from_harness_usage({"input_tokens": 200, "output_tokens": 45}),
            num_turns=1,
            exit_code=0,
            harness_session_id=f"sess-{inv.arm}",
            harness_reported_duration_ms=123.4,
        )

    adapter = ScriptedHarnessAdapter(_scripted_agent)

    rec_no_mem = run_trial(
        exp_home,
        "run-1",
        task_dir,
        TrialConfig(
            arm="no_memory",
            model="local-model",
            model_base_url="http://127.0.0.1:11434/v1",
            trial_id="t-pair-nomem",
        ),
        adapter=adapter,
    )
    rec_mem = run_trial(
        exp_home,
        "run-1",
        task_dir,
        TrialConfig(
            arm="memory",
            model="local-model",
            model_base_url="http://127.0.0.1:11434/v1",
            source_home=source_home,
            trial_id="t-pair-mem",
        ),
        adapter=adapter,
    )

    assert rec_no_mem.status == "completed", rec_no_mem.failure_detail
    assert rec_mem.status == "completed", rec_mem.failure_detail
    # Distinct clones and arm tool symmetry.
    assert observed["no_memory"]["clone_dir"] != observed["memory"]["clone_dir"]
    assert observed["no_memory"]["allowed_tools"] == DEFAULT_BASE_TOOLS
    assert observed["memory"]["allowed_tools"] == (
        *DEFAULT_BASE_TOOLS,
        "ToolSearch",
        "MCP:agent-memory",
    )
    assert observed["memory"]["recalled"] == ["answer() must return 42"]

    # Check record fields, clean repo_changes (no sanitized MCP diff), wall_time, tokens.
    for rec in (rec_no_mem, rec_mem):
        assert rec.schema_version == TRIAL_RECORD_SCHEMA_VERSION
        assert rec.status == "completed"
        assert rec.failure_category is None
        assert rec.repo_changes.base_commit == base_sha
        assert rec.repo_changes.changed_files == ("app.py", "trial-artifact.txt")
        assert rec.repo_changes.untracked_files == ("trial-artifact.txt",)
        assert "return 42" in rec.repo_changes.diff
        assert f"from {rec.arm}" in rec.repo_changes.diff
        assert ".factory/mcp.json" not in rec.repo_changes.changed_files
        assert rec.wall_time.total_s >= 0.0
        assert rec.wall_time.clone_s >= 0.0
        assert rec.wall_time.setup_s >= 0.0
        assert rec.wall_time.harness_s >= 0.0
        assert rec.wall_time.teardown_s >= 0.0
        assert rec.wall_time.harness_reported_duration_ms == 123.4
        assert rec.tokens.input_tokens == 200
        assert rec.tokens.output_tokens == 45
        assert rec.tokens.total_tokens == 245
        assert rec.tokens.thinking_tokens is None
        assert rec.tokens.cache_read_input_tokens is None
        assert rec.environment["sanitized_repo_mcp_files"] == [
            {"path": ".factory/mcp.json", "removed_servers": ["agent-memory"]}
        ]
        # Persisted JSON matches and preserves nulls.
        persisted = json.loads(rec.record_path.read_text("utf-8"))
        assert persisted["tokens"]["thinking_tokens"] is None
        assert persisted["tokens"]["input_tokens"] == 200

    assert rec_no_mem.paths["trial_home"] is None
    assert rec_mem.paths["trial_home"] is not None

    # MemoryServer was stopped cleanly (we can open trial-home DB directly) and contains
    # the trial's write, while source_home is byte-for-byte unchanged.
    trial_home = Path(rec_mem.paths["trial_home"])
    con = open_direct(trial_home / "memory.duckdb", read_only=True)
    try:
        sess_ids = [str(r[0]) for r in con.execute("SELECT session_id FROM sessions").fetchall()]
    finally:
        con.close()
    assert trial_write_session_id in sess_ids
    assert sha256_file(source_home / "memory.duckdb") == source_db_sha_before


def test_hidden_test_in_base_commit_and_manifest_tamper_and_wal_are_refused(
    tmp_path: Path,
) -> None:
    exp_home = tmp_path / "exp"
    adapter = ScriptedHarnessAdapter(lambda inv: HarnessResult(status="completed", last_reply="ok"))

    # 1. Hidden test already present in base commit is refused.
    repo_conflict, base_conflict, _ = _make_git_repo(tmp_path / "c", with_hidden_conflict=True)
    t_conflict = _write_task(
        exp_home / "tasks",
        "t-conflict",
        repo=repo_conflict,
        commit=base_conflict,
        hidden_tests={"tests/test_hidden.py": "assert True\n"},
    )
    with pytest.raises(UsefulnessError, match="hidden tests must not be in the clone"):
        run_trial(
            exp_home,
            "run-conflict",
            t_conflict,
            TrialConfig(arm="no_memory", model_base_url="http://127.0.0.1:11434/v1"),
            adapter=adapter,
        )

    # 2. Tampered task fails manifest verification when task-manifest.json exists.
    repo_ok, base_ok, _ = _make_git_repo(tmp_path / "ok")
    tasks_dir = exp_home / "tasks-m"
    t1 = _write_task(
        tasks_dir,
        "t-cal",
        repo=repo_ok,
        commit=base_ok,
        work_done_at="2026-11-10T00:00:00Z",
        task_family="f1",
    )
    _write_task(
        tasks_dir,
        "t-ho",
        repo=repo_ok,
        commit=base_ok,
        work_done_at="2026-11-20T00:00:00Z",
        task_family="f2",
    )
    store = UsefulnessRunStore(exp_home, "run-manifest")
    manifest = build_task_manifest(tasks_dir)
    store.write_task_manifest(manifest)

    # Modify request.md after manifest was written.
    (t1 / "request.md").write_text("Tampered request\n", encoding="utf-8")
    with pytest.raises(UsefulnessError, match="no longer matches manifest"):
        run_trial(
            exp_home,
            "run-manifest",
            t1,
            TrialConfig(arm="no_memory", model_base_url="http://127.0.0.1:11434/v1"),
            adapter=adapter,
        )

    # 3. Source home with a WAL file is refused.
    wal_home = tmp_path / "wal-source"
    initialize_home(Config(home=wal_home))
    (wal_home / "memory.duckdb.wal").write_bytes(b"wal")
    with pytest.raises(UsefulnessError, match="WAL file"):
        run_trial(
            exp_home,
            "run-wal",
            t_conflict,
            TrialConfig(
                arm="memory",
                model_base_url="http://127.0.0.1:11434/v1",
                source_home=wal_home,
            ),
            adapter=adapter,
        )


# ---------------------------------------------------------------------------
# DroidHarnessAdapter real-subprocess tests with a fake droid script
# ---------------------------------------------------------------------------


def test_droid_adapter_isolation_mcp_stream_json_and_transcript(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, base_sha, _ = _make_git_repo(tmp_path)
    exp_home = tmp_path / "exp"
    task_dir = _write_task(
        exp_home / "tasks", "t-droid", repo=repo, commit=base_sha, project="proj-x"
    )

    # Create a fake user ~/.factory dir containing auth files AND hooks/settings/mcp that
    # must NOT be linked into the trial harness_home.
    fake_user_factory = tmp_path / "user-factory"
    fake_user_factory.mkdir()
    (fake_user_factory / "auth.v2.file").write_text("tok", encoding="utf-8")
    (fake_user_factory / "hooks.json").write_text('{"SessionStart": ["bad"]}', encoding="utf-8")
    (fake_user_factory / "mcp.json").write_text('{"mcpServers": {"bad": {}}}', encoding="utf-8")
    (fake_user_factory / "settings.json").write_text('{"cloudSessionSync": true}', encoding="utf-8")

    # Simulate outer environment variables that must be stripped.
    monkeypatch.setenv("FACTORY_SESSION_ID", "outer-session-should-be-stripped")
    monkeypatch.setenv("AGENT_MEMORY_HOME", str(tmp_path / "outer-prod-home"))
    monkeypatch.setenv("AGENT_MEMORY_PORT", "9494")
    monkeypatch.delenv("FACTORY_API_KEY", raising=False)

    capture_file = tmp_path / "captured-invocation.json"
    fake_droid = _write_fake_droid(
        tmp_path / "fake-droid",
        f"""
import json, os, pathlib, sys

if sys.argv[1:] == ["--version"]:
    print("1.21.0-fake")
    sys.exit(0)

args = sys.argv[1:]
settings_path = args[args.index("--settings") + 1]
prompt_path = args[args.index("-f") + 1]
only_tools = args[args.index("--only-tools") + 1]
auto_level = args[args.index("--auto") + 1]
cwd_arg = args[args.index("--cwd") + 1]

factory_home = pathlib.Path(os.environ["FACTORY_HOME_OVERRIDE"])
mcp_cfg = json.loads((factory_home / ".factory" / "mcp.json").read_text("utf-8"))
settings_cfg = json.loads(pathlib.Path(settings_path).read_text("utf-8"))

info = {{
    "args": args,
    "only_tools": only_tools,
    "auto_level": auto_level,
    "prompt": pathlib.Path(prompt_path).read_text("utf-8"),
    "settings": settings_cfg,
    "mcp": mcp_cfg,
    "factory_home_files": sorted(p.name for p in (factory_home / ".factory").iterdir()),
    "env_stripped": {{
        k: (k in os.environ)
        for k in ("FACTORY_SESSION_ID", "AGENT_MEMORY_HOME", "AGENT_MEMORY_PORT")
    }},
    "auto_update": os.environ.get("FACTORY_DROID_AUTO_UPDATE_ENABLED"),
}}
pathlib.Path({str(capture_file)!r}).write_text(json.dumps(info), encoding="utf-8")

# Write a transcript at the Droid MEM-17 path.
sanitized = str(pathlib.Path(cwd_arg).resolve()).replace("/", "-")
sess_dir = factory_home / ".factory" / "sessions" / sanitized
sess_dir.mkdir(parents=True, exist_ok=True)
(sess_dir / "sess-fake-1.jsonl").write_text('{{"type":"session_start"}}\\n', encoding="utf-8")

# Edit the repo so repo_changes is populated.
(pathlib.Path(cwd_arg) / "app.py").write_text("def answer():\\n    return 42\\n", encoding="utf-8")

events = [
    {{
        "type": "system",
        "subtype": "init",
        "session_id": "sess-fake-1",
        "model": "claude-sonnet-4-6",
        "reasoning_effort": "high",
    }},
    {{
        "type": "tool_call",
        "id": "tc-1",
        "toolName": "agent-memory___recall",
        "parameters": {{"query": "answer"}},
    }},
    {{"type": "tool_result", "id": "tc-1", "isError": False}},
    {{"type": "message", "role": "assistant", "text": "Updated answer() to return 42."}},
    {{
        "type": "completion",
        "session_id": "sess-fake-1",
        "finalText": "Done: answer() returns 42.",
        "numTurns": 2,
        "durationMs": 456.0,
        "usage": {{
            "input_tokens": 300,
            "output_tokens": 50,
            "cache_read_input_tokens": 100,
            "ttft_ms": 80.5,
        }},
    }},
]
for ev in events:
    print(json.dumps(ev), flush=True)
""",
    )

    adapter = DroidHarnessAdapter(
        droid_bin=str(fake_droid),
        auth_source_dir=fake_user_factory,
    )
    record = run_trial(
        exp_home,
        "run-droid",
        task_dir,
        TrialConfig(
            arm="memory",
            model="claude-sonnet-4-6",
            reasoning_effort="high",
            model_base_url="http://127.0.0.1:11434/v1",
            trial_id="t-droid-mem",
        ),
        adapter=adapter,
    )

    captured = json.loads(capture_file.read_text("utf-8"))
    assert captured["auto_level"] == "high"
    assert "--disable-builtin-skills" in captured["args"]
    assert captured["only_tools"] == (
        "Read,LS,Glob,Grep,Edit,Create,Execute,ToolSearch,MCP:agent-memory"
    )
    assert captured["settings"] == {
        "hooks": {"hooksDisabled": True},
        "cloudSessionSync": False,
    }
    assert captured["auto_update"] == "false"
    assert captured["env_stripped"] == {
        "FACTORY_SESSION_ID": False,
        "AGENT_MEMORY_HOME": False,
        "AGENT_MEMORY_PORT": False,
    }
    # Auth file was symlinked; user hooks.json was NOT.
    assert "auth.v2.file" in captured["factory_home_files"]
    assert "hooks.json" not in captured["factory_home_files"]
    # Memory MCP server env points at trial home & task.project.
    mcp_env = captured["mcp"]["mcpServers"]["agent-memory"]["env"]
    assert mcp_env["AGENT_MEMORY_HOME"] == record.paths["trial_home"]
    assert mcp_env["AGENT_MEMORY_PROJECT"] == "proj-x"
    assert mcp_env["AGENT_MEMORY_AGENT"] == "factory-droid"

    assert record.status == "completed"
    assert record.failure_category is None
    assert record.harness == "droid"
    assert record.harness_version == "1.21.0-fake"
    assert record.harness_session_id == "sess-fake-1"
    assert record.last_reply == "Done: answer() returns 42."
    assert record.num_turns == 2
    assert len(record.tool_calls) == 1
    assert record.tool_calls[0].name == "agent-memory___recall"
    assert record.tool_calls[0].is_error is False
    assert record.tokens.input_tokens == 300
    assert record.tokens.output_tokens == 50
    assert record.tokens.cache_read_input_tokens == 100
    assert record.tokens.thinking_tokens is None
    assert record.tokens.total_tokens == 450
    assert record.paths["transcript_path"] is not None
    assert Path(record.paths["transcript_path"]).is_file()


def test_droid_adapter_wall_time_process_group_kill_and_sigkill_escalation(
    tmp_path: Path,
) -> None:
    import signal

    repo, base_sha, _ = _make_git_repo(tmp_path)
    exp_home = tmp_path / "exp"
    task_dir = _write_task(exp_home / "tasks", "t-timeout", repo=repo, commit=base_sha)
    child_pid_file = tmp_path / "grandchild.pid"

    fake_slow_droid = _write_fake_droid(
        tmp_path / "fake-slow-droid",
        f"""
import json, pathlib, subprocess, sys, time

if sys.argv[1:] == ["--version"]:
    print("1.21.0-fake")
    sys.exit(0)

child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
pathlib.Path({str(child_pid_file)!r}).write_text(str(child.pid), encoding="utf-8")

print(
    json.dumps({{"type": "system", "subtype": "init", "session_id": "sess-timeout"}}),
    flush=True,
)
print(
    json.dumps(
        {{
            "type": "tool_call",
            "id": "tc-slow",
            "toolName": "Execute",
            "parameters": {{"command": "sleep 30"}},
        }}
    ),
    flush=True,
)
time.sleep(30)
""",
    )

    adapter = DroidHarnessAdapter(droid_bin=str(fake_slow_droid))
    t0 = time.monotonic()
    record = run_trial(
        exp_home,
        "run-timeout",
        task_dir,
        TrialConfig(
            arm="no_memory",
            model="local-model",
            model_base_url="http://127.0.0.1:11434/v1",
            wall_time_limit_s=1.0,
            kill_grace_s=0.2,
            trial_id="t-timeout-1",
        ),
        adapter=adapter,
    )
    elapsed = time.monotonic() - t0

    assert elapsed < 5.0
    assert record.status == "failed"
    assert record.failure_category == "timeout"
    assert record.failure_detail is not None
    assert "wall-time limit" in record.failure_detail
    assert record.harness_session_id == "sess-timeout"
    assert len(record.tool_calls) == 1
    assert record.tool_calls[0].name == "Execute"
    assert record.tokens.input_tokens is None
    assert record.tokens.output_tokens is None
    assert record.record_path.is_file()

    # Confirm the grandchild process in the process group was also terminated.
    assert child_pid_file.exists(), "grandchild PID file was not written before timeout"
    child_pid = int(child_pid_file.read_text("utf-8").strip())
    for _ in range(20):
        try:
            os.kill(child_pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.05)
    with pytest.raises(ProcessLookupError):
        os.kill(child_pid, 0)

    # A SIGTERM-ignoring agent process is forcibly killed via SIGKILL after kill_grace_s.
    pid_file = tmp_path / "ignorer.pid"
    fake_ignorer = _write_fake_droid(
        tmp_path / "fake-sigterm-ignorer",
        f"""
import json, os, pathlib, signal, sys, time

if sys.argv[1:] == ["--version"]:
    print("1.21.0-fake")
    sys.exit(0)

signal.signal(signal.SIGTERM, signal.SIG_IGN)
pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid()), encoding="utf-8")
print(json.dumps({{"type": "system", "subtype": "init", "session_id": "sess-ign"}}), flush=True)
time.sleep(30)
""",
    )
    sigkill_rec = run_trial(
        exp_home,
        "run-sigkill",
        task_dir,
        TrialConfig(
            arm="no_memory",
            model="local-model",
            model_base_url="http://127.0.0.1:11434/v1",
            wall_time_limit_s=0.6,
            kill_grace_s=0.15,
            trial_id="t-sigkill-1",
        ),
        adapter=DroidHarnessAdapter(droid_bin=str(fake_ignorer)),
    )
    assert sigkill_rec.status == "failed"
    assert sigkill_rec.failure_category == "timeout"
    assert sigkill_rec.exit_code == -signal.SIGKILL
    assert pid_file.exists()
    pid = int(pid_file.read_text("utf-8").strip())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_droid_adapter_failure_classification_and_missing_binary(tmp_path: Path) -> None:
    repo, base_sha, _ = _make_git_repo(tmp_path)
    exp_home = tmp_path / "exp"
    task_dir = _write_task(exp_home / "tasks", "t-fail", repo=repo, commit=base_sha)

    for error_msg, expected_category in (
        ("Authentication failed: invalid API key", "auth_error"),
        ("insufficient permission to proceed. Re-run with --auto high", "permission_denied"),
        ("failed to connect to MCP server agent-memory", "tool_outage"),
        ("Model refused to fulfill request due to content policy", "model_refusal"),
        ("unexpected internal crash", "harness_error"),
    ):
        fake_fail_droid = _write_fake_droid(
            tmp_path / f"fake-fail-droid-{expected_category}",
            f"""
import json, sys

if sys.argv[1:] == ["--version"]:
    print("1.21.0-fake")
    sys.exit(0)

print(json.dumps({{
    "type": "result",
    "subtype": "failure",
    "is_error": True,
    "num_turns": 0,
    "result": {error_msg!r},
    "usage": {{"input_tokens": 0, "output_tokens": 0}},
}}), flush=True)
sys.exit(1)
""",
        )

        record = run_trial(
            exp_home,
            "run-fail",
            task_dir,
            TrialConfig(
                arm="no_memory",
                model="local-model",
                model_base_url="http://127.0.0.1:11434/v1",
                trial_id=f"t-fail-{expected_category}",
            ),
            adapter=DroidHarnessAdapter(droid_bin=str(fake_fail_droid)),
        )
        assert record.status == "failed"
        assert record.failure_category == expected_category
        assert record.last_reply is None
        # Pre-call failure with no ttft_ms must record missing tokens (None), not 0.
        assert record.tokens.input_tokens is None
        assert record.tokens.output_tokens is None
        assert record.record_path.is_file()

    # Missing binary records environment_error and keeps the trial record.
    nobin_record = run_trial(
        exp_home,
        "run-nobin",
        task_dir,
        TrialConfig(
            arm="no_memory",
            model="local-model",
            model_base_url="http://127.0.0.1:11434/v1",
            trial_id="t-nobin-1",
        ),
        adapter=DroidHarnessAdapter(droid_bin=str(tmp_path / "does-not-exist-droid")),
    )
    assert nobin_record.status == "failed"
    assert nobin_record.failure_category == "environment_error"
    assert nobin_record.record_path.is_file()


# ---------------------------------------------------------------------------
# CLI: `mem --home <exp_home> usefulness run-trial`
# ---------------------------------------------------------------------------


def test_cli_run_trial_end_to_end_and_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv(REMOTE_ENV, raising=False)
    repo, base_sha, _ = _make_git_repo(tmp_path)
    exp_home = tmp_path / "exp"
    _write_task(exp_home / "tasks", "t-cli", repo=repo, commit=base_sha)

    fake_droid = _write_fake_droid(
        tmp_path / "fake-cli-droid",
        """
import json, sys
if sys.argv[1:] == ["--version"]:
    print("1.21.0-fake")
    sys.exit(0)
print(
    json.dumps(
        {
            "type": "completion",
            "finalText": "CLI ok",
            "numTurns": 1,
            "durationMs": 12.0,
            "usage": {"input_tokens": 10, "output_tokens": 5},
        }
    ),
    flush=True,
)
""",
    )

    # 1. Default home refused.
    code = cli_main(
        [
            "--home",
            str(DEFAULT_HOME),
            "usefulness",
            "run-trial",
            "--run-id",
            "r1",
            "--task",
            str(exp_home / "tasks" / "t-cli"),
            "--arm",
            "no_memory",
            "--model-base-url",
            "http://127.0.0.1:11434/v1",
            "--droid-bin",
            str(fake_droid),
        ]
    )
    assert code == 1
    assert "default home" in capsys.readouterr().err

    # 2. Hosted model refused without REMOTE_ENV=1.
    code = cli_main(
        [
            "--home",
            str(exp_home),
            "usefulness",
            "run-trial",
            "--run-id",
            "r1",
            "--task",
            "t-cli",
            "--arm",
            "no_memory",
            "--droid-bin",
            str(fake_droid),
        ]
    )
    assert code == 1
    assert REMOTE_ENV in capsys.readouterr().err

    # 3. Successful run via task id and loopback model-base-url with --json.
    code = cli_main(
        [
            "--home",
            str(exp_home),
            "usefulness",
            "run-trial",
            "--run-id",
            "r1",
            "--task",
            "t-cli",
            "--arm",
            "no_memory",
            "--model-base-url",
            "http://127.0.0.1:11434/v1",
            "--droid-bin",
            str(fake_droid),
            "--trial-id",
            "cli-trial-1",
            "--json",
        ]
    )
    assert code == 0
    out = json.loads(capsys.readouterr().out)
    assert out["trial_id"] == "cli-trial-1"
    assert out["status"] == "completed"
    assert out["last_reply"] == "CLI ok"
    assert out["tokens"]["input_tokens"] == 10
    assert out["tokens"]["output_tokens"] == 5
    assert out["tokens"]["thinking_tokens"] is None


def test_parse_omp_stream_events_matches_live_schema():
    """Verify omp 19.9.1 --mode json parsing, no double-count, and None for missing tokens."""
    from agent_memory.usefulness import parse_omp_stream_events

    lines = [
        json.dumps(
            {
                "type": "session",
                "version": 3,
                "id": "00000000-0000-4000-8000-000000000101",
                "timestamp": "2027-01-01T03:01:31.047Z",
                "cwd": "/tmp/probe-repo",
            }
        ),
        json.dumps({"type": "advisor_cost_changed", "cost": 0}),
        json.dumps(
            {
                "type": "tool_execution_start",
                "toolCallId": "call_1",
                "toolName": "bash",
                "args": {"command": "mcp__agent_memory_recall ..."},
            }
        ),
        json.dumps(
            {
                "type": "tool_execution_end",
                "toolCallId": "call_1",
                "toolName": "bash",
                "isError": False,
                "result": {
                    "content": [{"type": "text", "text": "ok"}],
                    "details": {
                        "wallTimeMs": 295.75,
                        "toolCommands": [
                            {
                                "tool": "mcp__agent_memory_recall",
                                "mode": "help",
                                "exitCode": 0,
                                "args": {},
                            },
                            {
                                "tool": "mcp__agent_memory_recall",
                                "mode": "execute",
                                "exitCode": 0,
                                "args": {"query": "canary"},
                                "inner": {
                                    "serverName": "agent-memory",
                                    "mcpToolName": "recall",
                                    "isError": False,
                                },
                            },
                        ],
                    },
                },
            }
        ),
        json.dumps(
            {
                "type": "turn_end",
                "message": {
                    "role": "assistant",
                    "provider": "llama.cpp",
                    "model": "ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M",
                    "stopReason": "toolUse",
                    "duration": 1000.5,
                    "content": [],
                    "usage": {
                        "input": 5000,
                        "output": 200,
                        "cacheRead": 100,
                        "cacheWrite": 50,
                        "totalTokens": 5350,
                        "cost": {
                            "input": 0,
                            "output": 0,
                            "cacheRead": 0,
                            "cacheWrite": 0,
                            "total": 0,
                        },
                    },
                },
                "toolResults": [],
            }
        ),
        json.dumps(
            {
                "type": "turn_end",
                "message": {
                    "role": "assistant",
                    "provider": "llama.cpp",
                    "model": "ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M",
                    "stopReason": "stop",
                    "duration": 2500.25,
                    "content": [{"type": "text", "text": "UNKNOWN"}],
                    "usage": {
                        "input": 5282,
                        "output": 382,
                        "cacheRead": 0,
                        "cacheWrite": 0,
                        "totalTokens": 5664,
                        "cost": {
                            "input": 0,
                            "output": 0,
                            "cacheRead": 0,
                            "cacheWrite": 0,
                            "total": 0,
                        },
                    },
                },
                "toolResults": [],
            }
        ),
        # agent_end repeats the full conversation; must NOT double-count turn_end usage.
        json.dumps(
            {
                "type": "agent_end",
                "messages": [
                    {
                        "role": "assistant",
                        "provider": "llama.cpp",
                        "model": "ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M",
                        "stopReason": "stop",
                        "content": [{"type": "text", "text": "UNKNOWN"}],
                        "usage": {
                            "input": 99999,
                            "output": 99999,
                            "totalTokens": 199998,
                        },
                    }
                ],
            }
        ),
    ]
    parsed = parse_omp_stream_events(lines)
    assert parsed.session_id == "00000000-0000-4000-8000-000000000101"
    assert parsed.model == "llama.cpp/ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M"
    assert parsed.last_reply == "UNKNOWN"
    assert parsed.num_turns == 2
    assert parsed.saw_completion is True
    assert parsed.terminal_is_error is False
    assert parsed.duration_ms == 3500.75
    assert parsed.tokens.input_tokens == 10282
    assert parsed.tokens.output_tokens == 582
    assert parsed.tokens.cache_read_input_tokens == 100
    assert parsed.tokens.cache_creation_input_tokens == 50
    assert parsed.tokens.total_tokens == 11014
    assert parsed.tokens.thinking_tokens is None
    assert parsed.tokens.ttft_ms is None
    assert parsed.tokens.factory_credits is None
    # Outer bash + 1 executed toolCommand (mode="help" ignored).
    assert [(tc.name, tc.call_id, tc.is_error) for tc in parsed.tool_calls] == [
        ("bash", "call_1", False),
        ("mcp__agent_memory_recall", "call_1#cmd:1", False),
    ]


def test_omp_call_ids_match_between_runner_and_accounting(tmp_path):
    """Every recall_accounting call_id joins to record.tool_calls for 1-cmd and multi-cmd bash."""
    from agent_memory.adapters.omp_transcript import OmpAdapter
    from agent_memory.config import Config
    from agent_memory.db import MemoryServer, initialize_home
    from agent_memory.mcp_server.tools import MemoryTools
    from agent_memory.smoke import free_port
    from agent_memory.usefulness import (
        TrialLedgerBaseline,
        account_trial_recall,
        parse_omp_stream_events,
    )

    home = tmp_path / "omp-join"
    cfg = Config(home=home, port=free_port())
    initialize_home(cfg)
    srv = MemoryServer(cfg)
    srv.start()
    stopped = False
    try:
        tools = MemoryTools(cfg, "oh-my-pi", project="p1", harness_session_id="s-join")
        try:
            r_single = tools.recall("single")
            r_help = tools.recall("after help")
            r_m0 = tools.recall("multi 0")
            r_m1 = tools.recall("multi 1")
            r_pre = tools.recall("after pre-dispatch error")
        finally:
            tools.close()
        srv.stop()
        stopped = True

        bash_calls: list[tuple[str, str, list[dict[str, Any]]]] = [
            (
                "bash_single",
                "mcp__agent_memory_recall --query single",
                [
                    {
                        "tool": "mcp__agent_memory_recall",
                        "mode": "execute",
                        "exitCode": 0,
                        "args": {"query": "single"},
                        "inner": {
                            "serverName": "agent-memory",
                            "mcpToolName": "recall",
                            "isError": False,
                            "structuredContent": {"retrieval_id": r_single["retrieval_id"]},
                        },
                    }
                ],
            ),
            (
                "bash_help",
                "mcp__agent_memory_recall --help && mcp__agent_memory_recall --query after",
                [
                    {
                        "tool": "mcp__agent_memory_recall",
                        "mode": "help",
                        "exitCode": 0,
                        "args": {},
                    },
                    {
                        "tool": "mcp__agent_memory_recall",
                        "mode": "execute",
                        "exitCode": 0,
                        "args": {"query": "after help"},
                        "inner": {
                            "serverName": "agent-memory",
                            "mcpToolName": "recall",
                            "isError": False,
                            "structuredContent": {"retrieval_id": r_help["retrieval_id"]},
                        },
                    },
                ],
            ),
            (
                "bash_multi",
                "mcp__agent_memory_recall --query m0 && mcp__agent_memory_recall --query m1",
                [
                    {
                        "tool": "mcp__agent_memory_recall",
                        "mode": "execute",
                        "exitCode": 0,
                        "args": {"query": "multi 0"},
                        "inner": {
                            "serverName": "agent-memory",
                            "mcpToolName": "recall",
                            "isError": False,
                            "structuredContent": {"retrieval_id": r_m0["retrieval_id"]},
                        },
                    },
                    {
                        "tool": "mcp__agent_memory_recall",
                        "mode": "execute",
                        "exitCode": 0,
                        "args": {"query": "multi 1"},
                        "inner": {
                            "serverName": "agent-memory",
                            "mcpToolName": "recall",
                            "isError": False,
                            "structuredContent": {"retrieval_id": r_m1["retrieval_id"]},
                        },
                    },
                ],
            ),
            (
                "bash_pre",
                "mcp__agent_memory_recall && mcp__agent_memory_recall --query ok",
                [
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
                        "args": {"query": "after pre-dispatch error"},
                        "inner": {
                            "serverName": "agent-memory",
                            "mcpToolName": "recall",
                            "isError": False,
                            "structuredContent": {"retrieval_id": r_pre["retrieval_id"]},
                        },
                    },
                ],
            ),
        ]

        sid = "00000000-0000-4000-8000-000000000707"
        ndjson: list[str] = [json.dumps({"type": "session", "version": 3, "id": sid})]
        transcript_entries: list[dict[str, Any]] = [
            {"type": "session", "version": 3, "id": sid, "timestamp": "2027-01-01T07:00:00Z"},
            {
                "type": "message",
                "id": "u1",
                "timestamp": "2027-01-01T07:00:01Z",
                "message": {"role": "user", "content": [{"type": "text", "text": "go"}]},
            },
        ]
        for idx, (call_id, command, tool_commands) in enumerate(bash_calls):
            ndjson.append(
                json.dumps(
                    {
                        "type": "tool_execution_start",
                        "toolCallId": call_id,
                        "toolName": "bash",
                        "args": {"command": command},
                    }
                )
            )
            ndjson.append(
                json.dumps(
                    {
                        "type": "tool_execution_end",
                        "toolCallId": call_id,
                        "toolName": "bash",
                        "isError": False,
                        "result": {
                            "content": [{"type": "text", "text": "ok"}],
                            "details": {"toolCommands": tool_commands},
                        },
                    }
                )
            )
            transcript_entries.append(
                {
                    "type": "message",
                    "id": f"a{idx}",
                    "timestamp": f"2027-01-01T07:00:{10 + idx * 2:02d}Z",
                    "message": {
                        "role": "assistant",
                        "stopReason": "toolUse",
                        "content": [
                            {
                                "type": "toolCall",
                                "id": call_id,
                                "name": "bash",
                                "arguments": {"command": command},
                            }
                        ],
                    },
                }
            )
            transcript_entries.append(
                {
                    "type": "message",
                    "id": f"tr{idx}",
                    "timestamp": f"2027-01-01T07:00:{11 + idx * 2:02d}Z",
                    "message": {
                        "role": "toolResult",
                        "toolCallId": call_id,
                        "toolName": "bash",
                        "isError": False,
                        "content": [{"type": "text", "text": "ok"}],
                        "details": {"toolCommands": tool_commands},
                    },
                }
            )

        parsed = parse_omp_stream_events(ndjson)
        tool_call_ids = [tc.call_id for tc in parsed.tool_calls]
        # No outer bash call_id collides with any inner #cmd:<idx> entry.
        assert len(tool_call_ids) == len(set(tool_call_ids))
        runner_mcp_by_id = {
            tc.call_id: (tc.name, tc.is_error) for tc in parsed.tool_calls if tc.name != "bash"
        }
        assert runner_mcp_by_id == {
            "bash_single#cmd:0": ("mcp__agent_memory_recall", False),
            "bash_help#cmd:1": ("mcp__agent_memory_recall", False),
            "bash_multi#cmd:0": ("mcp__agent_memory_recall", False),
            "bash_multi#cmd:1": ("mcp__agent_memory_recall", False),
            "bash_pre#cmd:0": ("mcp__agent_memory_recall", True),
            "bash_pre#cmd:1": ("mcp__agent_memory_recall", False),
        }

        transcript = tmp_path / f"{sid}.jsonl"
        transcript.write_text(
            "\n".join(json.dumps(e) for e in transcript_entries) + "\n", encoding="utf-8"
        )
        ra = account_trial_recall(
            home,
            transcript_records=OmpAdapter().from_transcript(transcript),
            harness="omp",
            baseline=TrialLedgerBaseline.empty(),
        )
        assert ra.missing_record_count == 0
        assert ra.total_recalls == 5
        recall_call_ids = [r.call_id for r in ra.recalls]
        assert recall_call_ids == [
            "bash_single#cmd:0",
            "bash_help#cmd:1",
            "bash_multi#cmd:0",
            "bash_multi#cmd:1",
            "bash_pre#cmd:1",
        ]
        assert set(recall_call_ids) <= set(runner_mcp_by_id)
    finally:
        if not stopped:
            srv.stop()


def _write_fake_omp(path: Path, capture_file: Path, *, mode: str = "ok") -> Path:
    script = f"""#!{sys.executable}
import json, os, pathlib, sys, time

argv = sys.argv[1:]
if argv == ["--version"]:
    print("19.9.1")
    sys.exit(0)

if {mode!r} == "sleep":
    time.sleep(30)
    sys.exit(0)

if {mode!r} == "max_cost":
    print(json.dumps({{"type": "session", "version": 3, "id": "cost-sid"}}))
    sys.exit(3)

def opt_val(flag):
    if flag in argv:
        i = argv.index(flag)
        if i + 1 < len(argv):
            return argv[i + 1]
    return None

agent_dir = os.environ.get("PI_CODING_AGENT_DIR", "")
mcp_path = pathlib.Path(agent_dir) / "mcp.json" if agent_dir else None
mcp_data = json.loads(mcp_path.read_text()) if mcp_path and mcp_path.is_file() else None

repo_cwd = pathlib.Path(opt_val("--cwd") or ".")
repo_mcps = {{}}
for rel in (".factory/mcp.json", ".mcp.json", "mcp.json", ".omp/mcp.json", ".omp/.mcp.json"):
    p = repo_cwd / rel
    if p.is_file():
        repo_mcps[rel] = json.loads(p.read_text())

info = {{
    "argv": argv,
    "cwd": os.getcwd(),
    "pi_dir": agent_dir,
    "mcp_json": mcp_data,
    "repo_mcps": repo_mcps,
    "stripped": {{
        k: os.environ.get(k)
        for k in (
            "FACTORY_SESSION_ID",
            "AGENT_MEMORY_HOME",
            "AGENT_MEMORY_PORT",
            "OLLAMA_BASE_URL",
            "OLLAMA_HOST",
            "LM_STUDIO_BASE_URL",
        )
    }},
}}
pathlib.Path({str(capture_file)!r}).write_text(json.dumps(info))

session_dir = pathlib.Path(opt_val("--session-dir") or ".")
session_id = opt_val("--session-id") or "fake-omp-sid"
model_arg = opt_val("--model") or "llama.cpp/ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M"
provider, model_id = (model_arg.split("/", 1) if "/" in model_arg else ("llama.cpp", model_arg))

session_dir.mkdir(parents=True, exist_ok=True)
transcript = session_dir / f"2027-01-01T03-01-31-047Z_{{session_id}}.jsonl"
sess_ev = {{
    "type": "session",
    "version": 3,
    "id": session_id,
    "timestamp": "2027-01-01T03:01:31.047Z",
    "cwd": str(repo_cwd),
}}
user_ev = {{
    "type": "message",
    "id": "u1",
    "timestamp": "2027-01-01T03:01:31.100Z",
    "message": {{"role": "user", "content": [{{"type": "text", "text": argv[-1]}}]}},
}}
asst_ev = {{
    "type": "message",
    "id": "a1",
    "timestamp": "2027-01-01T03:01:32.000Z",
    "message": {{
        "role": "assistant",
        "provider": provider,
        "model": model_id,
        "stopReason": "stop",
        "content": [{{"type": "text", "text": "OMP fake ok"}}],
    }},
}}
transcript.write_text("\\n".join(json.dumps(e) for e in (sess_ev, user_ev, asst_ev)) + "\\n")

print(json.dumps(sess_ev))
print(json.dumps({{
    "type": "turn_end",
    "message": {{
        "role": "assistant",
        "provider": provider,
        "model": model_id,
        "stopReason": "stop",
        "duration": 125.5,
        "content": [{{"type": "text", "text": "OMP fake ok"}}],
        "usage": {{"input": 40, "output": 10, "cacheRead": 0, "cacheWrite": 0, "totalTokens": 50}},
    }},
    "toolResults": [],
}}))
print(json.dumps({{"type": "agent_end", "messages": []}}))
"""
    path.write_text(script, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def test_omp_harness_adapter_isolation_and_arms(tmp_path, monkeypatch):
    from agent_memory.usefulness import DEFAULT_OMP_BASE_TOOLS, OmpHarnessAdapter

    repo, _base_sha, _ = _make_git_repo(tmp_path, with_repo_mcp=True)
    # Also add omp-discoverable root mcp.json and .omp/mcp.json poison servers.
    (repo / "mcp.json").write_text(
        json.dumps({"mcpServers": {"agent-memory": {"command": "mem-mcp"}}}), encoding="utf-8"
    )
    (repo / ".omp").mkdir()
    (repo / ".omp" / "mcp.json").write_text(
        json.dumps({"mcpServers": {"agent-memory-2": {"command": "mem-mcp"}}}), encoding="utf-8"
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "add omp repo mcp poison")
    commit = _git(repo, "rev-parse", "HEAD")

    exp_home = tmp_path / "exp"
    task_dir = _write_task(exp_home / "tasks", "t-omp", repo=repo, commit=commit)

    monkeypatch.setenv("FACTORY_SESSION_ID", "outer-droid-sid")
    monkeypatch.setenv("AGENT_MEMORY_HOME", "/outer/prod")
    monkeypatch.setenv("AGENT_MEMORY_PORT", "9494")
    monkeypatch.setenv("OLLAMA_HOST", "http://should-be-cleared")

    mem_cap = tmp_path / "capture-mem.json"
    fake_omp = _write_fake_omp(tmp_path / "fake-omp", mem_cap)

    wording_file = tmp_path / "wording.json"
    wording_file.write_text(
        json.dumps(
            {
                "instructions": "OMP custom instructions",
                "descriptions": {"recall": "OMP recall desc", "cite": "OMP cite desc"},
                "enabled_tools": ["recall", "cite"],
            }
        ),
        encoding="utf-8",
    )

    rec_mem = run_trial(
        exp_home,
        "run-omp",
        task_dir,
        TrialConfig(
            arm="memory",
            model="ollama/gemma4:26b",
            reasoning_effort="low",
            base_tools=DEFAULT_OMP_BASE_TOOLS,
            model_base_url="http://127.0.0.1:11434",
            memory_tool_wording_file=wording_file,
            trial_id="t-omp-mem",
        ),
        adapter=OmpHarnessAdapter(omp_bin=str(fake_omp), include_server_instructions=True),
    )
    assert rec_mem.status == "completed"
    assert rec_mem.harness == "omp"
    assert rec_mem.harness_version == "19.9.1"
    assert rec_mem.last_reply == "OMP fake ok"
    assert rec_mem.tokens.input_tokens == 40
    assert rec_mem.tokens.output_tokens == 10
    assert rec_mem.tokens.total_tokens == 50
    assert rec_mem.tokens.thinking_tokens is None
    assert rec_mem.tokens.ttft_ms is None
    assert rec_mem.tokens.factory_credits is None
    assert rec_mem.environment["allowed_tools"] == list(DEFAULT_OMP_BASE_TOOLS)
    assert rec_mem.recall_accounting is not None
    assert rec_mem.recall_accounting.transcript_import.harness == "omp"
    assert rec_mem.recall_accounting.transcript_import.status == "imported"

    info = json.loads(mem_cap.read_text())
    argv = info["argv"]
    for flag in (
        "--untrusted-project",
        "--no-extensions",
        "--no-skills",
        "--no-rules",
        "--no-context-files",
        "--no-lsp",
        "--no-pty",
        "--no-judge",
        "--no-spotlight",
        "--offline",
        "--no-title",
        "--auto-approve",
        "--print",
        "--mode",
        "--only-mcp",
        "--thinking",
    ):
        assert flag in argv
    assert "--no-tools" not in argv
    assert argv[argv.index("--only-mcp") + 1] == "agent-memory"
    assert argv[argv.index("--tools") + 1] == "read,edit,write,bash,grep,glob"
    assert argv[argv.index("--thinking") + 1] == "low"
    assert info["stripped"]["FACTORY_SESSION_ID"] is None
    assert info["stripped"]["AGENT_MEMORY_HOME"] is None
    assert info["stripped"]["AGENT_MEMORY_PORT"] is None
    assert info["stripped"]["OLLAMA_HOST"] is None
    assert info["stripped"]["OLLAMA_BASE_URL"] == "http://127.0.0.1:11434"
    # Repo memory MCP servers stripped from all config locations.
    assert "agent-memory" not in info["repo_mcps"][".factory/mcp.json"]["mcpServers"]
    assert "lint-server" in info["repo_mcps"][".factory/mcp.json"]["mcpServers"]
    assert info["repo_mcps"]["mcp.json"]["mcpServers"] == {}
    assert info["repo_mcps"][".omp/mcp.json"]["mcpServers"] == {}
    # Isolated mcp.json holds oh-my-pi agent, wording file, and instructions: true.
    srv_cfg = info["mcp_json"]["mcpServers"]["agent-memory"]
    assert srv_cfg["instructions"] is True
    assert srv_cfg["env"]["AGENT_MEMORY_AGENT"] == "oh-my-pi"
    assert srv_cfg["env"]["AGENT_MEMORY_MCP_WORDING_FILE"]

    # no_memory arm: no mcp.json, --no-tools + --tools, no --only-mcp.
    nomem_cap = tmp_path / "capture-nomem.json"
    fake_omp_nomem = _write_fake_omp(tmp_path / "fake-omp-nomem", nomem_cap)
    rec_nomem = run_trial(
        exp_home,
        "run-omp",
        task_dir,
        TrialConfig(
            arm="no_memory",
            model="lm-studio/qwen/qwen3.8-27b",
            base_tools=DEFAULT_OMP_BASE_TOOLS,
            model_base_url="http://127.0.0.1:1234/v1",
            trial_id="t-omp-nomem",
        ),
        adapter=OmpHarnessAdapter(omp_bin=str(fake_omp_nomem)),
    )
    assert rec_nomem.status == "completed"
    assert rec_nomem.paths["mcp_config_path"] is None
    ninfo = json.loads(nomem_cap.read_text())
    assert ninfo["mcp_json"] is None
    assert "--no-tools" in ninfo["argv"]
    assert "--only-mcp" not in ninfo["argv"]
    assert ninfo["argv"][ninfo["argv"].index("--tools") + 1] == "read,edit,write,bash,grep,glob"
    assert ninfo["stripped"]["LM_STUDIO_BASE_URL"] == "http://127.0.0.1:1234/v1"


def test_omp_harness_adapter_timeout_exit3_and_forbidden_tools(tmp_path):
    from agent_memory.usefulness import OmpHarnessAdapter

    repo, base_sha, _ = _make_git_repo(tmp_path, with_repo_mcp=False)
    exp_home = tmp_path / "exp"
    task_dir = _write_task(exp_home / "tasks", "t-omp-err", repo=repo, commit=base_sha)

    sleep_omp = _write_fake_omp(tmp_path / "fake-omp-sleep", tmp_path / "cap-s.json", mode="sleep")
    rec_to = run_trial(
        exp_home,
        "run-omp-err",
        task_dir,
        TrialConfig(
            arm="no_memory",
            model="llama.cpp/ggml-org/gpt-oss-20b-GGUF:MXFP4",
            base_tools=("read", "bash"),
            model_base_url="http://127.0.0.1:9931",
            wall_time_limit_s=0.4,
            kill_grace_s=0.2,
            trial_id="t-omp-timeout",
        ),
        adapter=OmpHarnessAdapter(omp_bin=str(sleep_omp)),
    )
    assert rec_to.status == "failed"
    assert rec_to.failure_category == "timeout"

    cost_omp = _write_fake_omp(tmp_path / "fake-omp-cost", tmp_path / "cap-c.json", mode="max_cost")
    rec_cost = run_trial(
        exp_home,
        "run-omp-err",
        task_dir,
        TrialConfig(
            arm="no_memory",
            model="llama.cpp/ggml-org/gpt-oss-20b-GGUF:MXFP4",
            base_tools=("read", "bash"),
            model_base_url="http://127.0.0.1:9931",
            trial_id="t-omp-cost",
        ),
        adapter=OmpHarnessAdapter(omp_bin=str(cost_omp)),
    )
    assert rec_cost.status == "failed"
    assert rec_cost.exit_code == 3
    assert rec_cost.failure_category == "harness_error"
    assert "max-cost" in (rec_cost.failure_detail or "")

    # Built-in omp memory tools must be rejected.
    ok_omp = _write_fake_omp(tmp_path / "fake-omp-ok", tmp_path / "cap-o.json")
    rec_bad = run_trial(
        exp_home,
        "run-omp-err",
        task_dir,
        TrialConfig(
            arm="no_memory",
            model="llama.cpp/ggml-org/gpt-oss-20b-GGUF:MXFP4",
            base_tools=("read", "retain"),
            model_base_url="http://127.0.0.1:9931",
            trial_id="t-omp-badtool",
        ),
        adapter=OmpHarnessAdapter(omp_bin=str(ok_omp)),
    )
    assert rec_bad.status == "failed"
    assert rec_bad.failure_category == "environment_error"
    assert "retain" in (rec_bad.failure_detail or "")


def test_cli_run_trial_harness_omp(tmp_path, capsys):
    repo, base_sha, _ = _make_git_repo(tmp_path, with_repo_mcp=False)
    exp_home = tmp_path / "exp"
    _write_task(exp_home / "tasks", "t-omp-cli", repo=repo, commit=base_sha)
    fake_omp = _write_fake_omp(tmp_path / "fake-omp-cli", tmp_path / "cli-cap.json")

    bad_rc = cli_main(
        [
            "--home",
            str(exp_home),
            "usefulness",
            "run-trial",
            "--run-id",
            "r-omp",
            "--task",
            "t-omp-cli",
            "--arm",
            "no_memory",
            "--harness",
            "bogus",
            "--model-base-url",
            "http://127.0.0.1:9931",
        ]
    )
    assert bad_rc == 1
    assert "unsupported harness" in capsys.readouterr().err

    rc = cli_main(
        [
            "--home",
            str(exp_home),
            "usefulness",
            "run-trial",
            "--run-id",
            "r-omp",
            "--task",
            "t-omp-cli",
            "--arm",
            "no_memory",
            "--harness",
            "omp",
            "--omp-bin",
            str(fake_omp),
            "--no-server-instructions",
            "--model",
            "llama.cpp/ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M",
            "--model-base-url",
            "http://127.0.0.1:9931",
            "--trial-id",
            "omp-cli-1",
            "--json",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["harness"] == "omp"
    assert out["status"] == "completed"
    assert out["last_reply"] == "OMP fake ok"
    assert out["environment"]["allowed_tools"] == ["read", "edit", "write", "bash", "grep", "glob"]
    assert out["tokens"]["thinking_tokens"] is None


def test_omp_adapter_launch_oserror_and_keyboard_interrupt_keep_records(tmp_path: Path) -> None:
    """OmpHarnessAdapter handles missing binaries and real SIGINT interrupts cleanly."""
    import signal
    import threading

    from agent_memory.usefulness import OmpHarnessAdapter

    repo, base_sha, _ = _make_git_repo(tmp_path, with_repo_mcp=False)
    exp_home = tmp_path / "exp"
    task_dir = _write_task(exp_home / "tasks", "t-omp-faults", repo=repo, commit=base_sha)

    # 1. Missing binary -> environment_error with record persisted.
    missing_bin = tmp_path / "no-such-omp-binary"
    rec_missing = run_trial(
        exp_home,
        "run-omp-faults",
        task_dir,
        TrialConfig(
            arm="no_memory",
            model="llama.cpp/ggml-org/gpt-oss-20b-GGUF:MXFP4",
            base_tools=("read", "bash"),
            model_base_url="http://127.0.0.1:9931",
            trial_id="t-omp-missing-bin",
        ),
        adapter=OmpHarnessAdapter(omp_bin=str(missing_bin)),
    )
    assert rec_missing.status == "failed"
    assert rec_missing.failure_category == "environment_error"
    assert "failed to launch" in (rec_missing.failure_detail or "")
    assert rec_missing.record_path.is_file()

    # 2. Real KeyboardInterrupt (SIGINT) during omp execution kills child and records interrupted.
    ready_file = tmp_path / "omp-ready.pid"
    slow_omp = tmp_path / "fake-omp-interrupt"
    slow_omp.write_text(
        f"""#!{sys.executable}
import json, os, pathlib, sys, time

if sys.argv[1:] == ["--version"]:
    print("19.9.1")
    sys.exit(0)

print(json.dumps({{"type": "session", "version": 3, "id": "intr-sid"}}), flush=True)
pathlib.Path({str(ready_file)!r}).write_text(str(os.getpid()), encoding="utf-8")
time.sleep(30)
""",
        encoding="utf-8",
    )
    slow_omp.chmod(0o755)

    stop_watcher = threading.Event()

    def _send_sigint_when_ready() -> None:
        deadline = time.monotonic() + 10.0
        while not stop_watcher.is_set() and time.monotonic() < deadline:
            if ready_file.exists():
                time.sleep(0.05)
                if not stop_watcher.is_set():
                    signal.raise_signal(signal.SIGINT)
                return
            time.sleep(0.02)

    prev_sigint = signal.signal(signal.SIGINT, signal.default_int_handler)
    watcher = threading.Thread(target=_send_sigint_when_ready, daemon=True)
    watcher.start()
    try:
        rec_intr = run_trial(
            exp_home,
            "run-omp-faults",
            task_dir,
            TrialConfig(
                arm="no_memory",
                model="llama.cpp/ggml-org/gpt-oss-20b-GGUF:MXFP4",
                base_tools=("read", "bash"),
                model_base_url="http://127.0.0.1:9931",
                wall_time_limit_s=10.0,
                kill_grace_s=0.2,
                trial_id="t-omp-sigint",
            ),
            adapter=OmpHarnessAdapter(omp_bin=str(slow_omp)),
        )
    finally:
        stop_watcher.set()
        watcher.join(timeout=2.0)
        signal.signal(signal.SIGINT, prev_sigint)

    assert rec_intr.status == "failed"
    assert rec_intr.failure_category == "interrupted"
    assert rec_intr.harness_session_id == "intr-sid"
    assert rec_intr.record_path.is_file()
    assert ready_file.exists()
    child_pid = int(ready_file.read_text("utf-8").strip())
    for _ in range(20):
        try:
            os.kill(child_pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.05)
    with pytest.raises(ProcessLookupError):
        os.kill(child_pid, 0)


def test_run_trial_setup_failure_stops_memory_server_and_records_failed_trial(
    tmp_path: Path,
) -> None:
    """A failure during memory-server setup stops the started server and persists a failed trial."""
    import duckdb

    repo, base_sha, _ = _make_git_repo(tmp_path, with_repo_mcp=False)
    exp_home = tmp_path / "exp"
    task_dir = _write_task(exp_home / "tasks", "t-setup-fail", repo=repo, commit=base_sha)

    # Create a source home with an uninitialized DuckDB file so MemoryServer.start() starts,
    # then capture_trial_baseline() fails on missing ledger tables and exercises server.stop().
    broken_source = tmp_path / "broken-source-home"
    broken_source.mkdir(parents=True)
    con = duckdb.connect(str(broken_source / "memory.duckdb"))
    con.close()

    adapter_calls: list[str] = []

    def _never_called(inv: HarnessInvocation) -> HarnessResult:
        adapter_calls.append(inv.trial_id)
        return HarnessResult(status="completed", last_reply="should not run")

    rec = run_trial(
        exp_home,
        "run-setup-fail",
        task_dir,
        TrialConfig(
            arm="memory",
            model="local-model",
            model_base_url="http://127.0.0.1:11434/v1",
            source_home=broken_source,
            trial_id="t-setup-fail-1",
        ),
        adapter=ScriptedHarnessAdapter(_never_called),
    )

    assert adapter_calls == []
    assert rec.status == "failed"
    assert rec.failure_category == "environment_error"
    assert "trial setup failed" in (rec.failure_detail or "")
    assert rec.record_path.is_file()
    # Confirm the trial's MemoryServer stopped cleanly (trial DB can be opened directly).
    trial_db = Path(rec.paths["trial_home"] or "") / "memory.duckdb"
    assert trial_db.is_file()
    direct = duckdb.connect(str(trial_db))
    direct.close()
