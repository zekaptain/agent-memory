from __future__ import annotations

import io
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import duckdb
import pytest

from agent_memory import db
from agent_memory.cli import main, render_table
from agent_memory.db import ALL_TABLES
from agent_memory.smoke import free_port
from tests.support import seed_migrations_through


@dataclass(frozen=True)
class Mem:
    home: Path
    port: int
    capsys: pytest.CaptureFixture[str]

    def __call__(self, *args: str) -> tuple[int, str, str]:
        code = main(["--home", str(self.home), "--port", str(self.port), *args])
        out = self.capsys.readouterr()
        return code, out.out, out.err


@pytest.fixture
def mem(tmp_path, monkeypatch, capsys) -> Mem:
    for var in ("AGENT_MEMORY_HOME", "AGENT_MEMORY_HOST", "AGENT_MEMORY_PORT"):
        monkeypatch.delenv(var, raising=False)
    return Mem(home=tmp_path / "home", port=free_port(), capsys=capsys)


def test_cli_help_env_and_pre_init_guards(mem, monkeypatch):
    code, out, _ = mem("--version")
    assert (code, out.strip()) == (0, "nucifraga 0.1.1.post1")
    code, out, _ = mem("--help")
    assert code == 0
    for command in ("init", "migrate", "serve", "sql", "export", "smoke", "context", "recheck"):
        assert command in out

    with monkeypatch.context() as mp:
        mp.setenv("AGENT_MEMORY_HOST", "example.com")
        code, out, _ = mem("sql", "--help")
        assert code == 0
        assert "--direct" in out

        code, _, err = mem("init")
        assert code == 1
        assert err.startswith("mem: ")
        assert "not a local address" in err

    code, _, err = mem("sql", "--write", "SELECT 1")
    assert code == 2
    assert "--direct" in err

    code, _, err = mem("sql", "--direct", "SELECT 1")
    assert code == 1
    assert "mem init" in err


def test_init_and_direct_sql_export_lifecycle(mem):
    code, out, _ = mem("init")
    assert code == 0
    assert "created" in out
    assert "0001_init" in out
    code, out, _ = mem("init")
    assert code == 0
    assert "kept existing" in out
    assert "up to date" in out

    code, out, _ = mem(
        "sql", "--direct", "--json", "SELECT agent_id FROM agents ORDER BY 1 LIMIT 2"
    )
    assert code == 0
    assert json.loads(out) == [{"agent_id": "admission"}, {"agent_id": "amp"}]

    code, _, err = mem(
        "sql",
        "--direct",
        "INSERT INTO sessions (session_id, agent_id, capture_completeness, started_at) "
        "VALUES (uuidv7(), 'human', 'full', now())",
    )
    assert code == 1
    assert "read-only" in err.lower()

    code, _, _ = mem("export", "--direct")
    assert code == 0
    latest = mem.home / "export" / "latest"
    assert sorted(p.stem for p in latest.iterdir()) == sorted(ALL_TABLES)
    assert not list((mem.home / "export").glob(".tmp-*"))

    code, _, err = mem("sql", "SELECT 1")
    assert code == 1
    assert "Is `mem serve` running?" in err


def test_render_table():
    out = render_table(["a", "b"], [(1, None), ("x\ny", "z" * 10)], max_width=5)
    assert out.splitlines() == [
        "a    | b    ",
        "-----+------",
        "1    | NULL ",
        "x\\ny | zzzz…",
        "(2 rows)",
    ]
    assert render_table([], [], 5) == "OK"


def test_context_from_hook_never_exits_2_and_fails_open(mem, monkeypatch):
    import io

    code, _, _ = mem("context", "--from-hook", "--no-such-option")
    assert code == 1
    code, _, _ = mem("context", "--no-such-option")
    assert code == 2

    payload = json.dumps(
        {
            "session_id": "cli-hook-sess",
            "hook_event_name": "SessionStart",
            "source": "startup",
            "cwd": "/tmp/demo",
        }
    )
    monkeypatch.setattr("sys.stdin", io.StringIO(payload))
    code, out, _ = mem("context", "--from-hook")
    assert code == 0
    assert out == ""


def test_cli_and_mcp_helpers_do_not_eagerly_import_mcp_or_rich():
    script = """
import sys
import agent_memory.cli as cli

try:
    cli.main(["--version"])
except SystemExit:
    pass

# Neither CLI import nor non-help execution should import mcp or rich.
eager_before_help = [
    name
    for name in sys.modules
    if name in ("mcp", "mcp_types", "rich")
    or name.startswith(("mcp.", "mcp_types.", "rich."))
]
assert not eager_before_help, f"unexpected eager imports: {sorted(eager_before_help)}"

# Typer's own help renderer may import rich, but mcp must still stay unloaded.
try:
    cli.main(["event", "--help"])
except SystemExit:
    pass

from agent_memory.mcp_server import TOOL_NAMES, MemoryTools, ToolError, default_tool_wording

assert "recall" in TOOL_NAMES
assert default_tool_wording()["instructions"]
assert MemoryTools.__name__ == "MemoryTools"
assert issubclass(ToolError, ValueError)

loaded_mcp = [
    name
    for name in sys.modules
    if name in ("mcp", "mcp_types") or name.startswith(("mcp.", "mcp_types."))
]
assert not loaded_mcp, f"unexpected mcp imports: {sorted(loaded_mcp)}"
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr + result.stdout


def test_migrate_status_pending_and_changed_checksum(mem, tmp_path, capsys):
    mem("init")
    code, out, _ = mem("migrate", "--status")
    assert code == 0
    assert "0001_init" in out
    assert "applied" in out

    code, out, err = mem("migrate")
    assert (code, err) == (0, "")
    assert out == "applied: nothing to do\n"

    # A database seeded only through migration 1 applies the remaining real migrations.
    legacy_home = tmp_path / "legacy-home"
    legacy_home.mkdir()
    con = duckdb.connect(str(legacy_home / "memory.duckdb"))
    try:
        seed_migrations_through(con, 1)
    finally:
        con.close()
    legacy_mem = Mem(home=legacy_home, port=free_port(), capsys=capsys)
    code, out, err = legacy_mem("migrate")
    assert (code, err) == (0, "")
    assert out.startswith("applied: ")
    assert "0002_" in out
    assert "nothing to do" not in out
    code, out, err = legacy_mem("migrate")
    assert (code, err) == (0, "")
    assert out == "applied: nothing to do\n"

    # A migration whose stored checksum disagrees with the current file is flagged by --status.
    tampered_home = tmp_path / "tampered-home"
    tampered_home.mkdir()
    con = duckdb.connect(str(tampered_home / "memory.duckdb"))
    try:
        con.execute(db._BOOTSTRAP)
        con.execute(
            "INSERT INTO schema_migrations (version, name, checksum) VALUES (?, ?, ?)",
            [1, "init", "deadbeef"],
        )
    finally:
        con.close()
    tampered_mem = Mem(home=tampered_home, port=free_port(), capsys=capsys)
    code, out, err = tampered_mem("migrate", "--status")
    assert (code, err) == (0, "")
    assert "0001_init" in out
    assert "CHANGED SINCE APPLIED" in out


def test_live_cli_sql_export_and_smoke(live_cfg, down_cfg, tmp_path, monkeypatch, capsys):
    for var in ("AGENT_MEMORY_HOME", "AGENT_MEMORY_HOST", "AGENT_MEMORY_PORT"):
        monkeypatch.delenv(var, raising=False)
    live_mem = Mem(home=live_cfg.home, port=live_cfg.port, capsys=capsys)
    down_mem = Mem(home=down_cfg.home, port=down_cfg.port, capsys=capsys)

    code, out, err = live_mem("sql", "SELECT agent_id FROM agents ORDER BY 1 LIMIT 2")
    assert (code, err) == (0, "")
    assert "admission" in out
    assert "amp" in out
    assert "(2 rows)" in out

    with monkeypatch.context() as mp:
        mp.setattr("sys.stdin", io.StringIO("SELECT 42 AS answer"))
        code, out, err = live_mem("sql", "--json", "-")
        assert (code, err) == (0, "")
        assert json.loads(out) == [{"answer": 42}]

    export_out = tmp_path / "live-export"
    code, out, err = live_mem("export", "--out", str(export_out))
    assert (code, err) == (0, "")
    assert "exported " in out
    latest = export_out / "latest"
    assert sorted(p.stem for p in latest.iterdir()) == sorted(ALL_TABLES)

    code, out, err = live_mem("smoke", "--live")
    assert (code, err) == (0, "")
    assert "PASS" in out
    assert "FAIL" not in out
    assert "checks passed" in out

    code, _, err = down_mem("smoke", "--live")
    assert code == 1
    assert "Is `mem serve` running?" in err
