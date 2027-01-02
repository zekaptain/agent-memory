"""Tests for workspace-aware stack:<name> memory scopes, detection, SQL wildcards, and ranking."""

from __future__ import annotations

import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from agent_memory import model_call
from agent_memory.bridge import BridgeServer, run_context
from agent_memory.capture.extract import ExtractJob, extract_and_store
from agent_memory.cli import main as cli_main
from agent_memory.db import MemoryServer
from agent_memory.mcp_server import ranking
from agent_memory.mcp_server.tools import MemoryTools, ToolError
from agent_memory.scopes import (
    STACK_SCOPE_WILDCARD,
    detect_workspace_stacks,
    is_stack_scope,
    normalize_scope,
    normalize_stack_scope,
    scope_where_sql,
)


@pytest.fixture
def fresh_cfg(cfg):
    server = MemoryServer(cfg, export_interval_hours=0)
    server.start()
    try:
        yield cfg
    finally:
        server.stop()


def test_stack_scope_normalization_sql_and_score_boosts():
    assert normalize_stack_scope("python") == "stack:python"
    assert normalize_stack_scope("stack:Python") == "stack:python"
    assert normalize_stack_scope("  STACK: data-science_v2.1 ") == "stack:data-science_v2.1"

    assert is_stack_scope("stack:python") is True
    assert is_stack_scope("stack:data-science") is True
    assert is_stack_scope("stack:*") is False
    assert is_stack_scope("stack:") is False
    assert is_stack_scope("global") is False
    assert is_stack_scope("corvus") is False

    for bad in ("", "   ", "stack:", "stack:*", "stack:bad scope", "stack:-leading", "stack:a/b"):
        with pytest.raises(ValueError, match="invalid stack scope"):
            normalize_stack_scope(bad)

    # normalize_scope: blank, non-stack, concrete stack, and wildcard opt-in.
    assert normalize_scope("") == ""
    assert normalize_scope("   ") == ""
    assert normalize_scope("  my-project  ") == "my-project"
    assert normalize_scope("stack:Python") == "stack:python"
    assert normalize_scope("stack:*", allow_wildcard=True) == STACK_SCOPE_WILDCARD
    assert normalize_scope("  STACK:*  ", allow_wildcard=True) == STACK_SCOPE_WILDCARD
    with pytest.raises(ValueError, match="invalid stack scope"):
        normalize_scope("stack:*")
    with pytest.raises(ValueError, match="invalid stack scope"):
        normalize_scope("stack:bad scope", allow_wildcard=True)

    assert scope_where_sql(["*"]) == "TRUE"
    assert scope_where_sql([]) == "FALSE"
    assert scope_where_sql(["global", "corvus"]) == "m.scope IN ('global', 'corvus')"
    assert scope_where_sql([STACK_SCOPE_WILDCARD]) == "m.scope LIKE 'stack:%'"
    assert (
        scope_where_sql(["global", "corvus", STACK_SCOPE_WILDCARD], alias="r")
        == "(r.scope IN ('global', 'corvus') OR r.scope LIKE 'stack:%')"
    )
    # Concrete stack:* entries are subsumed when stack:* wildcard is also present.
    assert (
        scope_where_sql(["global", "stack:python", STACK_SCOPE_WILDCARD])
        == "(m.scope IN ('global') OR m.scope LIKE 'stack:%')"
    )
    assert scope_where_sql(["stack:python", STACK_SCOPE_WILDCARD]) == "m.scope LIKE 'stack:%'"

    matched = frozenset({"stack:python"})
    proj = ranking.score(1.0, 0.8, 0.9, "corvus", matched_stacks=matched)
    hit_stack = ranking.score(1.0, 0.8, 0.9, "stack:python", matched_stacks=matched)
    glob = ranking.score(1.0, 0.8, 0.9, "global", matched_stacks=matched)
    miss_stack = ranking.score(1.0, 0.8, 0.9, "stack:react", matched_stacks=matched)

    assert proj["scope_boost"] == 1.1
    assert hit_stack["scope_boost"] == 1.05
    assert glob["scope_boost"] == 1.0
    assert miss_stack["scope_boost"] == 0.95
    assert proj["score"] > hit_stack["score"] > glob["score"] > miss_stack["score"]
    for res in (proj, hit_stack, glob, miss_stack):
        assert set(res) == {"bm25", "importance", "confidence", "scope_boost", "score"}


def test_detect_workspace_stacks_js_ts_ecosystems_and_bounded_scans(tmp_path: Path):
    # >16 KiB package.json still detects JS/TS/React/Bun deps via bounded fallback.
    big_pkg = tmp_path / "big-js"
    big_pkg.mkdir()
    padding = ", ".join(f'"pad-{i}": "1.0.0"' for i in range(900))
    (big_pkg / "package.json").write_text(
        '{"name": "big", "packageManager": "bun@1.2.0", '
        '"dependencies": {"react": "^19.0.0", "typescript": "^5.0.0", ' + padding + "}}",
        encoding="utf-8",
    )
    assert detect_workspace_stacks(big_pkg) == [
        "stack:bun",
        "stack:frontend",
        "stack:javascript",
        "stack:react",
        "stack:typescript",
    ]

    # Directory with >64 entries (scandir truncation) still finds manifests and .git.
    crowded = tmp_path / "crowded"
    crowded.mkdir()
    for i in range(80):
        (crowded / f"file_{i:03d}.txt").write_text("x", encoding="utf-8")
    (crowded / "Cargo.toml").write_text('[package]\nname = "c"\n', encoding="utf-8")
    assert detect_workspace_stacks(crowded) == ["stack:rust"]

    web = tmp_path / "web-app"
    web.mkdir()
    (web / "tsconfig.json").write_text('{"compilerOptions": {}}\n', encoding="utf-8")
    (web / "bun.lock").write_text("", encoding="utf-8")
    (web / "package.json").write_text(
        json.dumps(
            {
                "name": "web-app",
                "dependencies": {"next": "15.0.0", "react": "19.0.0"},
                "devDependencies": {"@tailwindcss/vite": "4.0.0"},
            }
        ),
        encoding="utf-8",
    )
    assert detect_workspace_stacks(web) == [
        "stack:bun",
        "stack:frontend",
        "stack:javascript",
        "stack:nextjs",
        "stack:react",
        "stack:typescript",
    ]

    poly = tmp_path / "poly"
    poly.mkdir()
    (poly / "Cargo.toml").write_text('[package]\nname = "demo"\n', encoding="utf-8")
    (poly / "go.mod").write_text("module example.com/demo\n", encoding="utf-8")
    (poly / "compose.yml").write_text("services: {}\n", encoding="utf-8")
    (poly / "notebook.ipynb").write_text("{}", encoding="utf-8")
    assert detect_workspace_stacks(poly) == [
        "stack:data-science",
        "stack:docker",
        "stack:go",
        "stack:jupyter",
        "stack:python",
        "stack:rust",
    ]


def test_persistent_tools_picks_up_new_manifest_and_normalizes_read_scopes(
    fresh_cfg, tmp_path: Path
):
    ws = tmp_path / "evolving-ws"
    ws.mkdir()
    tools = MemoryTools(
        fresh_cfg, "oh-my-pi", harness_session_id="evolve-1", project="evo", cwd=str(ws)
    )
    try:
        tools.remember(
            "Always run uv run pytest in Python workspaces",
            "fact",
            scope="stack:python",
            trust_level="agent",
            importance=0.9,
        )
        # Initially empty workspace -> no detected stacks.
        ctx1 = tools.session_context()
        assert ctx1["detected_stacks"] == []
        assert [i["scope"] for i in ctx1["items"]] == []

        # Create pyproject.toml mid-session -> persistent MemoryTools observes it immediately.
        (ws / "pyproject.toml").write_text('[project]\nname = "evo"\n', encoding="utf-8")
        ctx2 = tools.session_context()
        assert ctx2["detected_stacks"] == ["stack:python"]
        assert [i["scope"] for i in ctx2["items"]] == ["stack:python"]

        # Explicit case-insensitive read scope normalizes to stack:python.
        found = tools.memory_search("pytest", scopes=["stack:Python"])
        assert [m["scope"] for m in found["memories"]] == ["stack:python"]

        # Passing both scopes and workspace_stacks raises ToolError instead of ignoring one.
        with pytest.raises(ToolError, match="cannot specify both scopes and workspace_stacks"):
            tools.session_context(scopes=["global"], workspace_stacks=["python"])
    finally:
        tools.close()


def test_detect_workspace_stacks_python_monorepo_walk_and_git_boundary(tmp_path: Path):
    ws = tmp_path / "ml-app"
    ws.mkdir()
    (ws / "pyproject.toml").write_text(
        """
[project]
name = "ml-app"
dependencies = [
    "marimo>=0.9",
    "torch==2.5.0",
    "duckdb>=1.2",
]

[project.optional-dependencies]
dev = ["scikit_learn>=1.5", "pandas"]
""",
        encoding="utf-8",
    )
    assert detect_workspace_stacks(ws) == [
        "stack:data-science",
        "stack:duckdb",
        "stack:marimo",
        "stack:ml",
        "stack:python",
        "stack:pytorch",
    ]

    # requirements.txt only
    req_ws = tmp_path / "req-app"
    req_ws.mkdir()
    (req_ws / "requirements.txt").write_text(
        "# comment with torch ignored\n-r base.txt\npolars>=1.0\njax[cpu]==0.4\n",
        encoding="utf-8",
    )
    assert detect_workspace_stacks(req_ws) == [
        "stack:data-science",
        "stack:ml",
        "stack:python",
    ]

    # Monorepo: parent has Python+Marimo, child has its own package.json + tsconfig.json.
    mono = tmp_path / "mono"
    (mono / ".git").mkdir(parents=True)
    (mono / "pyproject.toml").write_text(
        '[project]\nname = "mono"\ndependencies = ["marimo", "torch"]\n',
        encoding="utf-8",
    )
    child = mono / "apps" / "web"
    child.mkdir(parents=True)
    (child / "package.json").write_text('{"name": "web"}\n', encoding="utf-8")
    (child / "tsconfig.json").write_text("{}\n", encoding="utf-8")
    assert detect_workspace_stacks(child) == ["stack:javascript", "stack:typescript"]

    # Subdirectory without manifests walks up <= 3 levels to find parent manifest.
    nested = mono / "src" / "pkg" / "mod"
    nested.mkdir(parents=True)
    assert "stack:marimo" in detect_workspace_stacks(nested)

    # Deeper than 3 levels does not walk all the way to mono/pyproject.toml.
    too_deep = mono / "a" / "b" / "c" / "d"
    too_deep.mkdir(parents=True)
    assert detect_workspace_stacks(too_deep) == []

    # Stops at .git boundary and does not climb into outer directory's manifest.
    outer = tmp_path / "outer"
    outer.mkdir()
    (outer / "pyproject.toml").write_text('[project]\nname = "outer"\n', encoding="utf-8")
    inner = outer / "inner"
    (inner / ".git").mkdir(parents=True)
    inner_sub = inner / "sub"
    inner_sub.mkdir()
    (inner_sub / "helper.rs").write_text("fn main() {}\n", encoding="utf-8")
    assert detect_workspace_stacks(inner_sub) == ["stack:rust"]

    # Missing, empty, or file paths return [].
    assert detect_workspace_stacks(None) == []
    assert detect_workspace_stacks("") == []
    assert detect_workspace_stacks(tmp_path / "nonexistent") == []
    f = tmp_path / "afile.txt"
    f.write_text("hi", encoding="utf-8")
    assert detect_workspace_stacks(f) == []


def test_detect_workspace_stacks_poetry_uv_pipfile_setup_and_malformed_pyproject(tmp_path: Path):
    # Poetry dependencies, dev-dependencies, and dependency groups.
    poetry_ws = tmp_path / "poetry-app"
    poetry_ws.mkdir()
    (poetry_ws / "pyproject.toml").write_text(
        """
[tool.poetry]
name = "poetry-app"

[tool.poetry.dependencies]
python = "^3.12"
duckdb = "^1.2"

[tool.poetry.dev-dependencies]
marimo = "^0.9"

[tool.poetry.group.ml.dependencies]
torch = "^2.5"
""",
        encoding="utf-8",
    )
    assert detect_workspace_stacks(poetry_ws) == [
        "stack:data-science",
        "stack:duckdb",
        "stack:marimo",
        "stack:ml",
        "stack:python",
        "stack:pytorch",
    ]

    # uv dev-dependencies + PEP 735 dependency-groups.
    uv_ws = tmp_path / "uv-app"
    uv_ws.mkdir()
    (uv_ws / "pyproject.toml").write_text(
        """
[dependency-groups]
analysis = ["polars>=1.0"]

[tool.uv]
dev-dependencies = ["duckdb>=1.2"]
""",
        encoding="utf-8",
    )
    assert detect_workspace_stacks(uv_ws) == [
        "stack:data-science",
        "stack:duckdb",
        "stack:python",
    ]

    # Malformed pyproject.toml falls back to quoted requirement tokens on non-comment lines.
    malformed_ws = tmp_path / "malformed-toml"
    malformed_ws.mkdir()
    (malformed_ws / "pyproject.toml").write_text(
        """
[project
name = "broken"
# "torch>=2.0" is commented out and ignored
dependencies = [
    "duckdb>=1.2",
    "marimo>=0.9",
]
""",
        encoding="utf-8",
    )
    assert detect_workspace_stacks(malformed_ws) == [
        "stack:data-science",
        "stack:duckdb",
        "stack:marimo",
        "stack:python",
    ]

    # Pipfile (valid TOML and malformed fallback).
    pipfile_ws = tmp_path / "pipfile-app"
    pipfile_ws.mkdir()
    (pipfile_ws / "Pipfile").write_text(
        """
[packages]
pandas = "*"

[dev-packages]
duckdb = ">=1.2"
""",
        encoding="utf-8",
    )
    assert detect_workspace_stacks(pipfile_ws) == [
        "stack:data-science",
        "stack:duckdb",
        "stack:python",
    ]

    bad_pipfile_ws = tmp_path / "bad-pipfile-app"
    bad_pipfile_ws.mkdir()
    (bad_pipfile_ws / "Pipfile").write_text(
        "[packages\npolars>=1.0\n",
        encoding="utf-8",
    )
    assert detect_workspace_stacks(bad_pipfile_ws) == [
        "stack:data-science",
        "stack:python",
    ]

    # setup.py and setup.cfg.
    setup_py_ws = tmp_path / "setup-py-app"
    setup_py_ws.mkdir()
    (setup_py_ws / "setup.py").write_text(
        "from setuptools import setup\n"
        "setup(\n"
        '    name="app",\n'
        "    install_requires=[\n"
        '        "torch>=2.0",\n'
        '        "pandas",\n'
        "    ],\n"
        ")\n",
        encoding="utf-8",
    )
    assert detect_workspace_stacks(setup_py_ws) == [
        "stack:data-science",
        "stack:ml",
        "stack:python",
        "stack:pytorch",
    ]

    setup_cfg_ws = tmp_path / "setup-cfg-app"
    setup_cfg_ws.mkdir()
    (setup_cfg_ws / "setup.cfg").write_text(
        """
[metadata]
name = cfg-app

[options]
install_requires =
    polars>=1.0
    duckdb
""",
        encoding="utf-8",
    )
    assert detect_workspace_stacks(setup_cfg_ws) == [
        "stack:data-science",
        "stack:duckdb",
        "stack:python",
    ]


def test_session_context_stack_filtering_ordering_and_diagnostics(fresh_cfg, tmp_path: Path):
    ts_dir = tmp_path / "corvus-ts"
    ts_dir.mkdir()
    (ts_dir / "package.json").write_text('{"name": "corvus-ts"}\n', encoding="utf-8")
    (ts_dir / "tsconfig.json").write_text("{}\n", encoding="utf-8")
    (ts_dir / "bun.lock").write_text("", encoding="utf-8")

    py_dir = tmp_path / "notebook-py"
    py_dir.mkdir()
    (py_dir / "pyproject.toml").write_text(
        '[project]\nname = "notebook-py"\ndependencies = ["marimo", "torch"]\n',
        encoding="utf-8",
    )

    writer = MemoryTools(
        fresh_cfg,
        "factory-droid",
        harness_session_id="scopes-seed",
        project="corvus-ts",
        cwd=str(ts_dir),
    )
    try:
        # Write memories with deliberately inverted importance so we prove 3-tier scope ordering:
        # project (imp 0.3) -> stack:* (imp 0.6) -> global (imp 0.99).
        p_id = writer.remember(
            "Corvus project convention: run bun run ci",
            "procedure",
            scope="corvus-ts",
            importance=0.3,
            trust_level="agent",
        )["memory_id"]
        ts_id = writer.remember(
            "TypeScript rule: avoid non-null assertions in strict mode",
            "preference",
            scope="stack:TypeScript",  # tests normalization on write
            importance=0.6,
            trust_level="agent",
        )["memory_id"]
        g_id = writer.remember(
            "Global preference: keep responses direct and concise",
            "preference",
            scope="global",
            importance=0.99,
            trust_level="agent",
        )["memory_id"]
        py_id = writer.remember(
            "Python rule: prefer uv run pytest over bare pytest",
            "preference",
            scope="stack:python",
            importance=0.95,
            trust_level="agent",
        )["memory_id"]
        marimo_id = writer.remember(
            "Marimo rule: never mutate globals across reactive cells",
            "fact",
            scope="stack:marimo",
            importance=0.95,
            trust_level="agent",
        )["memory_id"]
        other_proj_id = writer.remember(
            "Other project secret: deployment port is 9443",
            "fact",
            scope="other-project",
            importance=0.99,
            trust_level="agent",
        )["memory_id"]
        # Invalid stack scopes are rejected on write.
        with pytest.raises(ToolError):
            writer.remember("Bad wildcard scope", "fact", scope="stack:*", trust_level="agent")
        with pytest.raises(ToolError):
            writer.remember("Empty stack scope", "fact", scope="stack:", trust_level="agent")

        # 1. TypeScript workspace session_context (live mode: no diagnostics fields).
        ts_ctx = writer.session_context()
        assert ts_ctx["degraded"] is False
        assert ts_ctx["detected_stacks"] == ["stack:bun", "stack:javascript", "stack:typescript"]
        assert ts_ctx["scopes"] == [
            "corvus-ts",
            "stack:bun",
            "stack:javascript",
            "stack:typescript",
            "global",
        ]
        assert "skipped_stack_count" not in ts_ctx
        assert "skipped_stacks" not in ts_ctx
        shown_ids = [item["memory_id"] for item in ts_ctx["items"]]
        assert shown_ids == [p_id, ts_id, g_id]
        assert py_id not in shown_ids
        assert marimo_id not in shown_ids
        assert other_proj_id not in shown_ids
        # Verify _session_score components distinguish project_scope vs stack_scope.
        assert ts_ctx["items"][0]["score_components"]["project_scope"] == 1.0
        assert ts_ctx["items"][0]["score_components"]["stack_scope"] == 0.0
        assert ts_ctx["items"][1]["score_components"]["project_scope"] == 0.0
        assert ts_ctx["items"][1]["score_components"]["stack_scope"] == 1.0
        assert ts_ctx["items"][2]["score_components"]["project_scope"] == 0.0
        assert ts_ctx["items"][2]["score_components"]["stack_scope"] == 0.0

        # 2. Preview diagnostics mode reports skipped stack counts & names without extra text.
        ts_diag = writer.session_context(include_diagnostics=True)
        assert ts_diag["skipped_stack_count"] == 2
        assert ts_diag["skipped_stacks"] == ["stack:marimo", "stack:python"]

        # 3. Explicit workspace_stacks override (both non-empty and empty []).
        override_ctx = writer.session_context(workspace_stacks=["marimo"], include_diagnostics=True)
        assert override_ctx["scopes"] == ["corvus-ts", "stack:marimo", "global"]
        assert [i["memory_id"] for i in override_ctx["items"]] == [p_id, marimo_id, g_id]
        assert override_ctx["skipped_stack_count"] == 2
        assert override_ctx["skipped_stacks"] == ["stack:python", "stack:typescript"]

        empty_stacks_ctx = writer.session_context(workspace_stacks=[], include_diagnostics=True)
        assert empty_stacks_ctx["scopes"] == ["corvus-ts", "global"]
        assert [i["memory_id"] for i in empty_stacks_ctx["items"]] == [p_id, g_id]
        assert empty_stacks_ctx["skipped_stack_count"] == 3
        assert empty_stacks_ctx["skipped_stacks"] == [
            "stack:marimo",
            "stack:python",
            "stack:typescript",
        ]

        # 4. Query-driven recall STILL discovers non-workspace stack:* memories on demand,
        # while keeping other-project strictly isolated!
        empty_search = writer.memory_search("")
        empty_ids = [m["memory_id"] for m in empty_search["memories"]]
        assert p_id in empty_ids
        assert ts_id in empty_ids
        assert g_id in empty_ids
        assert marimo_id not in empty_ids
        assert py_id not in empty_ids
        assert other_proj_id not in empty_ids

        query_search = writer.memory_search("marimo reactive cells")
        query_ids = [m["memory_id"] for m in query_search["memories"]]
        assert marimo_id in query_ids
        assert other_proj_id not in query_ids

        prompt_res = writer.prompt_context("marimo reactive cells", min_score=0.1)
        assert marimo_id in [i["memory_id"] for i in prompt_res["items"]]

        recall_res = writer.recall("marimo reactive cells")
        assert marimo_id in [i["memory_id"] for i in recall_res["items"]]
        top = recall_res["items"][0]
        assert top["scope"] == "stack:marimo"
        assert top["score_components"]["scope_boost"] == 0.95

        inspect_res = writer.memory_inspect(memory_id=marimo_id)
        assert inspect_res["found"] is True
        assert inspect_res["mode"] == "memory_sources"
        assert inspect_res["memory_id"] == marimo_id

        # Other project's memory remains invisible to default query-driven recall & inspect.
        other_search = writer.memory_search("deployment port 9443")
        assert other_proj_id not in [m["memory_id"] for m in other_search["memories"]]
        assert writer.memory_inspect(memory_id=other_proj_id)["found"] is False
    finally:
        writer.close()

    # 5. Python+Marimo workspace includes stack:python + stack:marimo, excludes stack:typescript.
    py_tools = MemoryTools(
        fresh_cfg,
        "factory-droid",
        harness_session_id="scopes-py",
        project="notebook-py",
        cwd=str(py_dir),
    )
    try:
        py_ctx = py_tools.session_context(include_diagnostics=True)
        py_shown = [item["memory_id"] for item in py_ctx["items"]]
        assert py_id in py_shown
        assert marimo_id in py_shown
        assert g_id in py_shown
        assert ts_id not in py_shown
        assert p_id not in py_shown
        assert py_ctx["skipped_stack_count"] == 1
        assert py_ctx["skipped_stacks"] == ["stack:typescript"]
    finally:
        py_tools.close()


def test_graph_discovers_stack_relations_and_bridge_and_cli_stack_flag(fresh_cfg, tmp_path: Path):
    ts_dir = tmp_path / "bridge-ts"
    ts_dir.mkdir()
    (ts_dir / "tsconfig.json").write_text("{}\n", encoding="utf-8")

    server = BridgeServer(fresh_cfg, "oh-my-pi")
    try:
        # Write a stack:python relation via bridge memory_write (normalizing stack:Python).
        w1 = server.handle_line(
            json.dumps(
                {
                    "id": "w1",
                    "op": "memory_write",
                    "harness_session_id": "bs-1",
                    "project": "bridge-ts",
                    "cwd": str(ts_dir),
                    "args": {
                        "relation": {
                            "subject": "marimo",
                            "predicate": "replaces",
                            "object": "jupyter",
                        },
                        "scope": "stack:Python",
                        "trust_level": "agent",
                    },
                }
            )
        )
        assert w1 is not None
        assert w1["ok"] is True

        # Graph inspect from TS workspace finds the stack:python relation via stack:* default.
        g1 = server.handle_line(
            json.dumps(
                {
                    "id": "g1",
                    "op": "memory_inspect",
                    "harness_session_id": "bs-1",
                    "project": "bridge-ts",
                    "cwd": str(ts_dir),
                    "args": {"entity": "marimo"},
                }
            )
        )
        assert g1 is not None
        assert g1["ok"] is True
        assert any(
            "marimo" in t.lower() and "jupyter" in t.lower() for t in g1["result"]["triples"]
        )

        # Bridge session_context supports include_diagnostics and workspace_stacks.
        sc_default = server.handle_line(
            json.dumps(
                {
                    "id": "sc1",
                    "op": "session_context",
                    "harness_session_id": "bs-1",
                    "project": "bridge-ts",
                    "cwd": str(ts_dir),
                    "args": {"include_diagnostics": True},
                }
            )
        )
        assert sc_default is not None
        assert sc_default["ok"] is True
        assert sc_default["result"]["shown_count"] == 0
        assert sc_default["result"]["skipped_stack_count"] == 1
        assert sc_default["result"]["skipped_stacks"] == ["stack:python"]

        sc_override = server.handle_line(
            json.dumps(
                {
                    "id": "sc2",
                    "op": "session_context",
                    "harness_session_id": "bs-1",
                    "project": "bridge-ts",
                    "cwd": str(ts_dir),
                    "args": {"workspace_stacks": ["python"], "include_diagnostics": True},
                }
            )
        )
        assert sc_override is not None
        assert sc_override["ok"] is True
        assert sc_override["result"]["shown_count"] == 1
        assert sc_override["result"]["skipped_stack_count"] == 0
    finally:
        server.close()

    # CLI `mem context --stack python --json` forwards workspace_stacks.
    buf = io.StringIO()
    res = run_context(
        fresh_cfg,
        project="bridge-ts",
        cwd=str(ts_dir),
        workspace_stacks=["python"],
        as_json=True,
        stdout=buf,
    )
    assert res["shown_count"] == 1
    assert "stack:python" in res["scopes"]
    parsed = json.loads(buf.getvalue())
    assert parsed["shown_count"] == 1

    code = cli_main(
        [
            "--home",
            str(fresh_cfg.home),
            "--port",
            str(fresh_cfg.port),
            "context",
            "--project",
            "bridge-ts",
            "--cwd",
            str(ts_dir),
            "--stack",
            "python",
            "--json",
        ]
    )
    assert code == 0


@dataclass
class _StubLocalServer:
    items: list[dict[str, Any]]
    model: str = "gemma4:26b"
    kind: str = "ollama"
    local: bool = True
    url: str = "http://localhost:11434/api/chat"

    def send(self, ask: model_call.Ask) -> model_call.Reply:
        return model_call.Reply(
            text=json.dumps({"items": self.items}),
            thinking="",
            cut_off=False,
            snapshot=self.model,
            latency_ms=3.0,
        )


def test_extract_normalizes_stack_scope_and_handles_invalid_stack_scope(live_cfg, tmp_path: Path):
    tools = MemoryTools(
        live_cfg,
        "oh-my-pi",
        harness_session_id="extract-stack-1",
        project="proj-a",
        cwd=str(tmp_path),
    )
    try:
        stub = _StubLocalServer(
            items=[
                {
                    "standing": "explicit_user",
                    "type": "preference",
                    "content": "Always use uv run pytest for Python test suites",
                    "scope": "stack:Python",
                },
                {
                    "standing": "explicit_user",
                    "type": "fact",
                    "content": "Project API listens on port 8765",
                    "scope": "stack:*",
                },
            ]
        )
        outcome = extract_and_store(
            tools,
            ExtractJob(
                kind="extract_turn",
                harness_session_id="extract-stack-1",
                project="proj-a",
                cwd=str(tmp_path),
                text=(
                    "Remember that we always use uv run pytest for Python test suites, "
                    "and our project API listens on port 8765."
                ),
            ),
            server=stub,
        )
        assert outcome.status == "extracted"
        assert outcome.written == 2
        res = tools.memory_search("uv run pytest")
        scopes_by_text = {m["content"]: m["scope"] for m in res["memories"]}
        assert scopes_by_text["Always use uv run pytest for Python test suites"] == "stack:python"

        res2 = tools.memory_search("port 8765")
        scopes_by_text2 = {m["content"]: m["scope"] for m in res2["memories"]}
        # Invalid "stack:*" from model fell back to project scope ("proj-a").
        assert scopes_by_text2["Project API listens on port 8765"] == "proj-a"
    finally:
        tools.close()
