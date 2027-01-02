"""Tests for `mem service` OS service lifecycle management (macOS launchd & Linux systemd)."""

from __future__ import annotations

import json
import os
import plistlib
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from agent_memory import service
from agent_memory.config import DEFAULT_PORT, Config
from agent_memory.db import MemoryClient, MemoryServer, initialize_home, open_direct
from agent_memory.smoke import free_port
from tests.support import insert_rows, new_id, run_serve_until_sigterm
from tests.test_cli import Mem

EXPECTED_STATUS_KEYS = {
    "platform",
    "manager",
    "label",
    "unit_path",
    "installed",
    "running",
    "pid",
    "mem",
    "home",
    "port",
    "log_path",
}


class FakeRunner:
    """Record subprocess commands and return canned CompletedProcess responses."""

    def __init__(self, handler=None) -> None:
        self.calls: list[list[str]] = []
        self._handler = handler

    def __call__(self, cmd: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
        self.calls.append(cmd)
        if self._handler is not None:
            result = self._handler(cmd)
        else:
            result = subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if check and result.returncode != 0:
            raise service.ServiceError(f"{' '.join(cmd)} exited with {result.returncode}")
        return result


@pytest.fixture
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys):
    for var in ("AGENT_MEMORY_HOME", "AGENT_MEMORY_HOST", "AGENT_MEMORY_PORT"):
        monkeypatch.delenv(var, raising=False)
    fake_home = tmp_path / "userhome"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(fake_home / ".config"))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    mem_home = tmp_path / "ledger"
    port = free_port()
    mem = Mem(home=mem_home, port=port, capsys=capsys)
    return mem, fake_home, mem_home, port


# --- Help & root option resolution ---


def test_service_help_subcommands_and_bad_env_help(isolated_env, monkeypatch):
    mem, *_ = isolated_env
    code, out, _ = mem("--help")
    assert code == 0
    assert "service" in out

    code, out, _ = mem("service", "--help")
    assert code == 0
    for sub in ("install", "start", "stop", "restart", "status", "logs", "uninstall", "upgrade"):
        assert sub in out

    with monkeypatch.context() as mp:
        mp.setenv("AGENT_MEMORY_HOST", "example.com")
        code, out, _ = mem("service", "status", "--help")
        assert code == 0
        assert "--json" in out


# --- Label isolation ---


def test_canonical_and_scoped_labels(isolated_env):
    _, fake_home, mem_home, port = isolated_env
    default_home = fake_home / ".agent-memory"

    assert service.service_label(default_home, DEFAULT_PORT, platform="darwin") == (
        "com.agent-memory.serve"
    )
    assert service.service_label(default_home, DEFAULT_PORT, platform="linux") == (
        "agent-memory.service"
    )
    assert service.service_label(default_home, DEFAULT_PORT, platform="unsupported") is None

    # Non-default home or port produces deterministic scoped labels distinct from default.
    mac_custom_home = service.service_label(mem_home, DEFAULT_PORT, platform="darwin")
    mac_custom_home_2 = service.service_label(mem_home, DEFAULT_PORT, platform="darwin")
    mac_custom_port = service.service_label(default_home, port, platform="darwin")
    assert mac_custom_home == mac_custom_home_2
    assert mac_custom_home is not None
    assert mac_custom_home.startswith("com.agent-memory.serve.")
    assert mac_custom_home != mac_custom_port

    linux_custom = service.service_label(mem_home, port, platform="linux")
    assert linux_custom is not None
    assert linux_custom.startswith("agent-memory-")
    assert linux_custom.endswith(".service")
    assert linux_custom != "agent-memory.service"


# --- Unit rendering & escaping ---


def test_launchd_plist_rendering_escaping_and_legacy_parsing(tmp_path: Path):
    home = tmp_path / "home & <dev> '1'"
    home.mkdir()
    mem_bin = tmp_path / "bin dir" / "mem"
    log = home / "serve.log"
    err_log = home / "serve.err.log"
    data = service.render_launchd_plist(
        label="com.agent-memory.serve.abc123",
        mem_path=mem_bin,
        home=home,
        port=9555,
        log_path=log,
        log_max_bytes=2048,
        log_backups=2,
    )
    parsed = plistlib.loads(data)
    assert parsed["Label"] == "com.agent-memory.serve.abc123"
    assert parsed["ProgramArguments"] == [
        str(mem_bin),
        "--home",
        str(home.resolve()),
        "--port",
        "9555",
        "serve",
        "--log-file",
        str(log.resolve()),
        "--log-max-bytes",
        "2048",
        "--log-backups",
        "2",
    ]
    assert parsed["EnvironmentVariables"] == {
        "AGENT_MEMORY_HOME": str(home.resolve()),
        "AGENT_MEMORY_PORT": "9555",
    }
    assert parsed["RunAtLoad"] is True
    assert parsed["KeepAlive"] == {"SuccessfulExit": False}
    assert parsed["ThrottleInterval"] == 30
    assert parsed["ExitTimeOut"] == 30
    # launchd must not hold serve.log open or rotation would hit split-inode writes.
    assert parsed["StandardOutPath"] == "/dev/null"
    assert parsed["StandardErrorPath"] == str(err_log.resolve())

    plist_file = tmp_path / "test.plist"
    plist_file.write_bytes(data)
    info = service._parse_launchd_plist(plist_file)
    assert info.mem == str(mem_bin)
    assert info.home == str(home.resolve())
    assert info.port == 9555

    legacy = plistlib.dumps(
        {
            "Label": "com.agent-memory.serve",
            "ProgramArguments": ["/opt/homebrew/bin/mem", "serve"],
            "EnvironmentVariables": {"AGENT_MEMORY_HOME": str(tmp_path / "h")},
        }
    )
    legacy_file = tmp_path / "legacy.plist"
    legacy_file.write_bytes(legacy)
    legacy_info = service._parse_launchd_plist(legacy_file)
    assert legacy_info.mem == "/opt/homebrew/bin/mem"
    assert legacy_info.home == str(tmp_path / "h")
    assert legacy_info.port is None


def test_systemd_unit_rendering_escaping_and_newline_rejection(tmp_path: Path):
    home = tmp_path / 'my home "100%" $dir'
    home.mkdir()
    mem_bin = tmp_path / "path with space" / "mem"
    log = home / "serve.log"
    err_log = home / "serve.err.log"
    raw = service.render_systemd_unit(
        mem_path=mem_bin,
        home=home,
        port=9666,
        log_path=log,
        log_max_bytes=4096,
        log_backups=4,
    )
    text = raw.decode("utf-8")
    assert "Restart=on-failure\n" in text
    assert "RestartSec=30\n" in text
    assert "TimeoutStopSec=30\n" in text
    assert "100%%" in text
    assert "$$dir" in text
    assert "--log-file" in text
    assert "--log-max-bytes 4096" in text
    assert "--log-backups 4" in text
    assert "StandardOutput=null\n" in text
    assert f"StandardError=append:{str(err_log.resolve()).replace('%', '%%')}\n" in text
    assert (
        str(log.resolve()).replace("%", "%%")
        not in text.split("ExecStart=", 1)[1].split("\n", 1)[1]
    )
    assert "WantedBy=default.target\n" in text

    unit_file = tmp_path / "agent-memory.service"
    unit_file.write_bytes(raw)
    info = service._parse_systemd_unit(unit_file)
    assert info.mem == str(mem_bin)
    assert info.home == str(home.resolve())
    assert info.port == 9666

    with pytest.raises(service.ServiceError, match="newline"):
        service.render_systemd_unit(
            mem_path=Path("/bad\npath/mem"),
            home=tmp_path,
            port=9494,
            log_path=tmp_path / "serve.log",
        )


def test_resolve_mem_priority(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    explicit = tmp_path / "custom-mem"
    assert service._resolve_mem(explicit) == explicit.absolute()

    fake_python_dir = tmp_path / "venv" / "bin"
    fake_python_dir.mkdir(parents=True)
    fake_python = fake_python_dir / "python3"
    monkeypatch.setattr(sys, "executable", str(fake_python))
    monkeypatch.setattr("shutil.which", lambda _: "/usr/local/bin/mem")
    assert service._resolve_mem(None) == Path("/usr/local/bin/mem").absolute()

    sibling_mem = fake_python_dir / "mem"
    sibling_mem.write_text("#!/bin/sh\n")
    assert service._resolve_mem(None) == sibling_mem.absolute()


# --- macOS launchd lifecycle ---


def test_macos_install_status_restart_stop_uninstall(isolated_env, monkeypatch):
    mem, fake_home, mem_home, port = isolated_env
    initialize_home(Config(home=mem_home, port=port))
    monkeypatch.setattr(service, "_platform", lambda: ("darwin", "launchd"))
    monkeypatch.setattr(service.os, "getuid", lambda: 501)

    launch_agents = fake_home / "Library" / "LaunchAgents"
    launch_agents.mkdir(parents=True)
    admit_plist = launch_agents / "com.agent-memory.admit.plist"
    admit_plist.write_text("<plist>admit</plist>")
    serve_log = mem_home / "serve.log"
    serve_log.write_text("started\n")

    state: dict[str, Any] = {"loaded": False, "running": False, "pid": None}

    def handler(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        if cmd[:2] == ["launchctl", "print"]:
            if not state["loaded"]:
                return subprocess.CompletedProcess(cmd, 113, "", "Could not find service")
            if state["running"]:
                out = f"gui/501/x = {{\n\tstate = running\n\tpid = {state['pid']}\n}}\n"
            else:
                out = "gui/501/x = {\n\tstate = not running\n}\n"
            return subprocess.CompletedProcess(cmd, 0, out, "")
        if cmd[:2] == ["launchctl", "bootstrap"]:
            state["loaded"] = True
            state["running"] = True
            state["pid"] = 12345
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if cmd[:2] == ["launchctl", "kickstart"]:
            state["running"] = True
            state["pid"] = 54321 if "-k" in cmd else (state["pid"] or 12345)
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if cmd[:2] == ["launchctl", "bootout"]:
            state["loaded"] = False
            state["running"] = False
            state["pid"] = None
            return subprocess.CompletedProcess(cmd, 0, "", "")
        raise AssertionError(f"unexpected command: {cmd}")

    runner = FakeRunner(handler)
    monkeypatch.setattr(service, "_run", runner)

    label = service.service_label(mem_home, port, platform="darwin")
    assert label is not None
    unit_path = launch_agents / f"{label}.plist"
    custom_mem = mem_home / "bin" / "mem"

    # Install
    code, out, err = mem("service", "install", "--mem", str(custom_mem))
    assert code == 0, err
    assert unit_path.is_file()
    assert "installed" in out
    assert ["launchctl", "bootstrap", "gui/501", str(unit_path)] in runner.calls
    inode = unit_path.stat().st_ino

    # Idempotent re-install preserves inode and does not bounce launchd.
    runner.calls.clear()
    code, out, err = mem("service", "install", "--mem", str(custom_mem))
    assert code == 0, err
    assert "already up to date" in out
    assert unit_path.stat().st_ino == inode
    assert all(c[:2] == ["launchctl", "print"] for c in runner.calls)

    # Status JSON contract
    code, out, err = mem("service", "status", "--json")
    assert code == 0, err
    payload = json.loads(out)
    assert set(payload.keys()) == EXPECTED_STATUS_KEYS
    assert payload == {
        "platform": "darwin",
        "manager": "launchd",
        "label": label,
        "unit_path": str(unit_path),
        "installed": True,
        "running": True,
        "pid": 12345,
        "mem": str(custom_mem.absolute()),
        "home": str(mem_home.resolve()),
        "port": port,
        "log_path": str(serve_log.resolve()),
    }

    # Changing --mem reloads unit cleanly.
    other_mem = mem_home / "bin" / "mem-v2"
    runner.calls.clear()
    code, out, err = mem("service", "install", "--mem", str(other_mem))
    assert code == 0, err
    assert "installed" in out
    assert ["launchctl", "bootout", f"gui/501/{label}"] in runner.calls
    assert ["launchctl", "bootstrap", "gui/501", str(unit_path)] in runner.calls

    # Restart uses kickstart -k when loaded.
    runner.calls.clear()
    code, out, err = mem("service", "restart")
    assert code == 0, err
    assert ["launchctl", "kickstart", "-k", f"gui/501/{label}"] in runner.calls
    assert "restarted" in out

    # Stop boots out cleanly; repeating stop is a no-op.
    code, out, err = mem("service", "stop")
    assert code == 0, err
    assert "stopped" in out
    code, out, err = mem("service", "stop")
    assert code == 0, err
    assert "not running" in out

    # Start bootstraps when unloaded, then uninstall removes only the managed plist.
    code, out, err = mem("service", "start")
    assert code == 0, err
    assert "started" in out

    code, out, err = mem("service", "uninstall")
    assert code == 0, err
    assert "removed" in out
    assert not unit_path.exists()
    assert admit_plist.is_file()
    assert (mem_home / "memory.duckdb").is_file()
    assert (mem_home / "token").is_file()
    assert serve_log.is_file()

    # Idempotent second uninstall.
    code, out, err = mem("service", "uninstall")
    assert code == 0, err
    assert "not installed" in out


# --- Linux systemd lifecycle ---


def test_linux_install_status_restart_stop_uninstall(isolated_env, monkeypatch):
    mem, fake_home, mem_home, port = isolated_env
    initialize_home(Config(home=mem_home, port=port))
    monkeypatch.setattr(service, "_platform", lambda: ("linux", "systemd"))

    state = {"loaded": False, "active": False, "pid": 0}

    def handler(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        if cmd[:3] == ["systemctl", "--user", "show"]:
            load = "loaded" if state["loaded"] else "not-found"
            active = "active" if state["active"] else "inactive"
            out = f"LoadState={load}\nActiveState={active}\nMainPID={state['pid']}\n"
            return subprocess.CompletedProcess(cmd, 0, out, "")
        if cmd[:3] == ["systemctl", "--user", "daemon-reload"]:
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if cmd[:3] == ["systemctl", "--user", "enable"]:
            state["loaded"] = True
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if cmd[:3] == ["systemctl", "--user", "start"]:
            state["active"] = True
            state["pid"] = 4242
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if cmd[:3] == ["systemctl", "--user", "restart"]:
            state["active"] = True
            state["pid"] = 4343
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if cmd[:3] == ["systemctl", "--user", "stop"]:
            state["active"] = False
            state["pid"] = 0
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if cmd[:3] == ["systemctl", "--user", "disable"]:
            state["loaded"] = False
            return subprocess.CompletedProcess(cmd, 0, "", "")
        raise AssertionError(f"unexpected command: {cmd}")

    runner = FakeRunner(handler)
    monkeypatch.setattr(service, "_run", runner)

    label = service.service_label(mem_home, port, platform="linux")
    assert label is not None
    unit_path = fake_home / ".config" / "systemd" / "user" / label
    custom_mem = mem_home / "bin" / "mem"

    code, out, err = mem("service", "install", "--mem", str(custom_mem))
    assert code == 0, err
    assert unit_path.is_file()
    assert ["systemctl", "--user", "daemon-reload"] in runner.calls
    assert ["systemctl", "--user", "enable", label] in runner.calls
    assert "Next: mem service start" in out
    inode = unit_path.stat().st_ino

    # Idempotent re-install preserves inode.
    code, out, err = mem("service", "install", "--mem", str(custom_mem))
    assert code == 0, err
    assert "already up to date" in out
    assert unit_path.stat().st_ino == inode

    # Start and verify JSON status.
    code, _, err = mem("service", "start")
    assert code == 0, err
    code, out, err = mem("service", "status", "--json")
    assert code == 0, err
    payload = json.loads(out)
    assert set(payload.keys()) == EXPECTED_STATUS_KEYS
    assert payload["platform"] == "linux"
    assert payload["manager"] == "systemd"
    assert payload["label"] == label
    assert payload["installed"] is True
    assert payload["running"] is True
    assert payload["pid"] == 4242

    # Changed re-install while active triggers restart.
    runner.calls.clear()
    code, _, err = mem("service", "install", "--mem", str(mem_home / "bin" / "mem2"))
    assert code == 0, err
    assert ["systemctl", "--user", "restart", label] in runner.calls

    # Stop + human status output.
    code, _, err = mem("service", "stop")
    assert code == 0, err
    code, out, err = mem("service", "status")
    assert code == 0, err
    assert "running    no" in out

    # Uninstall stops/disables/removes unit and leaves ledger intact.
    code, out, err = mem("service", "uninstall")
    assert code == 0, err
    assert "removed" in out
    assert not unit_path.exists()
    assert ["systemctl", "--user", "disable", label] in runner.calls
    assert ["systemctl", "--user", "daemon-reload"] in runner.calls
    assert (mem_home / "memory.duckdb").is_file()
    assert (mem_home / "token").is_file()


def test_unsupported_platform(isolated_env, monkeypatch):
    mem, *_ = isolated_env
    monkeypatch.setattr(service, "_platform", lambda: ("unsupported", None))

    code, out, err = mem("service", "status", "--json")
    assert code == 0, err
    payload = json.loads(out)
    assert set(payload.keys()) == EXPECTED_STATUS_KEYS
    assert payload["platform"] == "unsupported"
    assert payload["manager"] is None
    assert payload["label"] is None
    assert payload["unit_path"] is None
    assert payload["installed"] is False
    assert payload["running"] is False
    assert payload["pid"] is None

    code, _, err = mem("service", "install")
    assert code == 1
    assert "Unsupported platform" in err


# --- Logs ---


def test_logs_missing_and_tail(isolated_env):
    mem, _, mem_home, _ = isolated_env
    code, _, err = mem("service", "logs")
    assert code == 1
    assert "No log file" in err

    mem_home.mkdir(parents=True, exist_ok=True)
    err_log = mem_home / "serve.err.log"
    err_log.write_text("boom\n")
    code, _, err = mem("service", "logs")
    assert code == 1
    assert "serve.err.log" in err

    log_file = mem_home / "serve.log"
    log_file.write_text("".join(f"line {i}\n" for i in range(1, 11)))

    code, out, err = mem("service", "logs", "--lines", "3")
    assert code == 0, err
    assert out == "line 8\nline 9\nline 10\n"

    # When the active log is shorter than --lines, tail seamlessly spans rotated backups.
    (mem_home / "serve.log.2").write_text("old-2a\nold-2b\n")
    (mem_home / "serve.log.1").write_text("old-1a\nold-1b\n")
    log_file.write_text("cur-a\n")
    code, out, err = mem("service", "logs", "--lines", "4")
    assert code == 0, err
    assert out == "old-2b\nold-1a\nold-1b\ncur-a\n"

    (mem_home / "serve.log.1").unlink()
    (mem_home / "serve.log.2").unlink()
    log_file.write_text("")
    code, out, err = mem("service", "logs", "--lines", "5")
    assert code == 0, err
    assert out == ""


def test_rotating_log_stream_rotates_prunes_and_disables(tmp_path: Path):
    from agent_memory.log_rotation import RotatingLogStream

    rotate_dir = tmp_path / "rotate"
    rotate_dir.mkdir()
    log_file = rotate_dir / "serve.log"
    # Simulate stale backups from an earlier higher backup_count.
    (rotate_dir / "serve.log.5").write_text("stale\n")

    with RotatingLogStream(log_file, max_bytes=30, backup_count=3) as stream:
        assert (log_file.stat().st_mode & 0o777) == 0o600
        assert not (rotate_dir / "serve.log.5").exists()
        for idx in range(10):
            stream.write(f"entry-{idx:02d}-padding\n")  # 17 bytes each

    assert log_file.is_file()
    backups = sorted(p.name for p in rotate_dir.glob("serve.log*"))
    assert backups == ["serve.log", "serve.log.1", "serve.log.2", "serve.log.3"]
    # Each line is 17 bytes, max_bytes is 30 -> 1 line per file across 4 files.
    assert log_file.read_text() == "entry-09-padding\n"
    assert (rotate_dir / "serve.log.1").read_text() == "entry-08-padding\n"
    assert (rotate_dir / "serve.log.2").read_text() == "entry-07-padding\n"
    assert (rotate_dir / "serve.log.3").read_text() == "entry-06-padding\n"

    # Re-opening an oversized existing log rotates immediately on startup.
    log_file.write_text("x" * 100)
    with RotatingLogStream(log_file, max_bytes=30, backup_count=2) as stream:
        assert not (rotate_dir / "serve.log.3").exists()
        assert (rotate_dir / "serve.log.1").read_text() == "x" * 100
        stream.write("fresh\n")
    assert log_file.read_text() == "fresh\n"

    zero_dir = tmp_path / "zero"
    zero_dir.mkdir()
    zero_log = zero_dir / "serve.log"
    with RotatingLogStream(zero_log, max_bytes=20, backup_count=0) as stream:
        stream.write("first-line-12345\n")
        stream.write("second-line-1234\n")
    assert zero_log.read_text() == "second-line-1234\n"
    assert list(zero_dir.glob("serve.log.*")) == []

    # max_bytes=0 disables rotation completely.
    with RotatingLogStream(zero_log, max_bytes=0, backup_count=3) as stream:
        stream.write("z" * 200)
    assert len(zero_log.read_text()) > 200
    assert list(zero_dir.glob("serve.log.*")) == []


def test_follow_log_detects_rotation_by_inode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    log_file = tmp_path / "serve.log"
    log_file.write_text("old-1\nold-2\n")
    captured: list[str] = []

    class FakeStdout:
        def write(self, text: str) -> int:
            captured.append(text)
            return len(text)

        def flush(self) -> None:
            pass

    ticks = 0

    def fake_sleep(_seconds: float) -> None:
        nonlocal ticks
        ticks += 1
        if ticks == 1:
            # Replace inode with a brand-new file larger than the previous one.
            rotated = tmp_path / "serve.log.new"
            rotated.write_text("after-rotation-line-1\nafter-rotation-line-2\n")
            rotated.replace(log_file)
            return
        raise KeyboardInterrupt

    monkeypatch.setattr(service.sys, "stdout", FakeStdout())
    monkeypatch.setattr(service.time, "sleep", fake_sleep)

    service._follow_log(log_file, lines=2)
    assert "".join(captured) == ("old-1\nold-2\nafter-rotation-line-1\nafter-rotation-line-2\n")


def test_serve_log_file_foreground_and_startup_errors(isolated_env, capsys):
    _, _, mem_home, port = isolated_env
    cfg = Config(home=mem_home, port=port)
    initialize_home(cfg)
    base_args = (
        "--export-interval-hours",
        "0",
        "--transcript-poll-seconds",
        "0",
        "--message-fts-poll-seconds",
        "0",
    )

    # Foreground run without --log-file writes lifecycle lines to terminal stdout.
    code, out, err = run_serve_until_sigterm(cfg, args=base_args)
    assert code == 0, err
    assert "serving " in out
    assert "stopped" in out
    assert err == ""

    # Managed run with --log-file writes stdout/stderr to the rotating log file only.
    log_file = mem_home / "serve.log"
    code, out, err = run_serve_until_sigterm(
        cfg,
        args=(
            *base_args,
            "--log-file",
            str(log_file),
            "--log-max-bytes",
            "1024",
            "--log-backups",
            "2",
        ),
    )
    assert code == 0
    assert out == ""
    assert err == ""
    text = log_file.read_text()
    assert "serving " in text
    assert "stopped" in text

    error_log = mem_home / "serve-error.log"
    code, out, err = Mem(home=cfg.home, port=cfg.port, capsys=capsys)(
        "serve", "--log-file", str(error_log), "--memory-limit", "lots"
    )
    assert code == 1
    assert out == ""
    assert err == ""
    assert "mem: 'lots' is not a memory limit" in error_log.read_text()


def test_shipped_launchd_template_uses_rotating_log_file():
    template = Path(__file__).resolve().parent.parent / "scripts" / "com.agent-memory.serve.plist"
    parsed = plistlib.loads(template.read_bytes())
    assert "--log-file" in parsed["ProgramArguments"]
    assert parsed["StandardOutPath"] == "/dev/null"
    assert parsed["StandardErrorPath"].endswith("/serve.err.log")


# --- Upgrade ---


def _linux_systemd_boundary(
    cfg: Config,
    monkeypatch: pytest.MonkeyPatch,
    *,
    start_server_on_start: bool = True,
    stop_polls_before_inactive: int = 0,
    on_stop=None,
    on_start=None,
) -> tuple[FakeRunner, dict[str, Any], dict[str, MemoryServer | None], str]:
    """Wire the allowed OS service-manager boundary to a real MemoryServer."""
    monkeypatch.setattr(service, "_platform", lambda: ("linux", "systemd"))
    label = service.service_label(cfg.home, cfg.port, platform="linux")
    assert label is not None

    state: dict[str, Any] = {"loaded": False, "active": False, "pid": 0, "stop_polls": 0}
    holder: dict[str, MemoryServer | None] = {"server": None}

    def handler(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        if cmd[:3] == ["systemctl", "--user", "show"]:
            load = "loaded" if state["loaded"] else "not-found"
            if state["stop_polls"] > 0:
                state["stop_polls"] -= 1
                active = "active"
                pid = os.getpid()
            else:
                active = "active" if state["active"] else "inactive"
                pid = state["pid"]
            out = f"LoadState={load}\nActiveState={active}\nMainPID={pid}\n"
            return subprocess.CompletedProcess(cmd, 0, out, "")
        if cmd[:3] == ["systemctl", "--user", "daemon-reload"]:
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if cmd[:3] == ["systemctl", "--user", "enable"]:
            state["loaded"] = True
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if cmd[:3] == ["systemctl", "--user", "start"]:
            if on_start is not None:
                on_start(state, holder)
            else:
                if start_server_on_start and holder["server"] is None:
                    srv = MemoryServer(cfg, export_interval_hours=0)
                    srv.start()
                    holder["server"] = srv
                state["active"] = True
                state["pid"] = os.getpid()
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if cmd[:3] == ["systemctl", "--user", "stop"]:
            if holder["server"] is not None:
                holder["server"].stop()
                holder["server"] = None
            state["active"] = False
            state["pid"] = 0
            state["stop_polls"] = stop_polls_before_inactive
            if on_stop is not None:
                on_stop()
            return subprocess.CompletedProcess(cmd, 0, "", "")
        raise AssertionError(f"unexpected command: {cmd}")

    runner = FakeRunner(handler)
    monkeypatch.setattr(service, "_run", runner)
    return runner, state, holder, label


def test_upgrade_healthy_without_and_with_installed_service(isolated_env, monkeypatch):
    mem, _, mem_home, port = isolated_env
    cfg = Config(home=mem_home, port=port)
    initialize_home(cfg)

    runner, _, holder, label = _linux_systemd_boundary(
        cfg, monkeypatch, stop_polls_before_inactive=1
    )
    try:
        # Before installing the unit, upgrade uses direct audit and migrate and skips service steps.
        code, out, err = mem("service", "upgrade")
        assert code == 0, err
        assert "audit: clean" in out
        assert "skipping stop" in out
        assert "applied: nothing to do" in out
        assert "skipping restart" in out
        assert "skipping live smoke check" in out

        assert mem("service", "install", "--mem", str(mem_home / "bin" / "mem"))[0] == 0
        assert mem("service", "start")[0] == 0
        runner.calls.clear()

        code, out, err = mem("service", "upgrade")
        assert code == 0, err
        assert "audit: clean (0 errors, 0 warnings)" in out
        assert f"stopped {label}" in out
        assert "applied: nothing to do" in out
        assert f"started {label}" in out
        assert "checks passed" in out
        assert "FAIL" not in out

        stop_idx = runner.calls.index(["systemctl", "--user", "stop", label])
        start_idx = runner.calls.index(["systemctl", "--user", "start", label])
        assert stop_idx < start_idx
        show_between = [
            c
            for c in runner.calls[stop_idx + 1 : start_idx]
            if c[:3] == ["systemctl", "--user", "show"]
        ]
        assert len(show_between) >= 2

        with MemoryClient.from_config(cfg) as client:
            assert client.query("SELECT 1")[1] == [(1,)]
    finally:
        if holder["server"] is not None:
            holder["server"].stop()


def test_upgrade_aborts_before_stop_on_audit_failure(isolated_env, monkeypatch):
    mem, _, mem_home, port = isolated_env
    cfg = Config(home=mem_home, port=port)
    initialize_home(cfg)

    # Seed a genuine audit error (retrieval claims returned=1 with zero retrieval_items).
    now = datetime.now(UTC)
    sid = new_id()
    eid = new_id()
    rid = new_id()
    con = open_direct(cfg.db_path)
    try:
        insert_rows(
            con,
            {
                "sessions": [
                    {
                        "session_id": sid,
                        "agent_id": "factory-droid",
                        "capture_completeness": "full",
                        "started_at": now,
                    }
                ],
                "events": [
                    {
                        "event_id": eid,
                        "session_id": sid,
                        "seq": 1,
                        "kind": "memory_recall",
                        "role": "memory",
                        "content": "recall",
                        "ts": now,
                    }
                ],
                "retrievals": [
                    {
                        "retrieval_id": rid,
                        "session_id": sid,
                        "request_event_id": eid,
                        "query_text": "recall",
                        "scopes": ["global"],
                        "strategy": "bm25",
                        "candidates": 1,
                        "returned": 1,
                    }
                ],
            },
        )
    finally:
        con.close()

    runner, state, holder, label = _linux_systemd_boundary(cfg, monkeypatch)
    try:
        assert mem("service", "install", "--mem", str(mem_home / "bin" / "mem"))[0] == 0
        assert mem("service", "start")[0] == 0
        runner.calls.clear()

        code, out, err = mem("service", "upgrade")
        assert code == 1
        assert "retrieval_item_count_mismatch" in out
        assert "Aborted before stopping" in err
        assert ["systemctl", "--user", "stop", label] not in runner.calls

        # Also verify unreachable live ledger triggers audit_read_failed (exit 2) without stopping.
        assert holder["server"] is not None
        holder["server"].stop()
        holder["server"] = None
        state["active"] = True
        runner.calls.clear()

        code, out, err = mem("service", "upgrade")
        assert code == 2
        assert "audit_read_failed" in out
        assert "Aborted before stopping" in err
        assert ["systemctl", "--user", "stop", label] not in runner.calls
    finally:
        if holder["server"] is not None:
            holder["server"].stop()


def test_upgrade_strict_aborts_on_warning(isolated_env, monkeypatch):
    mem, _, mem_home, port = isolated_env
    cfg = Config(home=mem_home, port=port)
    initialize_home(cfg)

    # A session row with no events produces a real capture_empty_session warning.
    con = open_direct(cfg.db_path)
    try:
        insert_rows(
            con,
            {
                "sessions": [
                    {
                        "session_id": new_id(),
                        "agent_id": "factory-droid",
                        "capture_completeness": "full",
                        "started_at": datetime.now(UTC),
                    }
                ]
            },
        )
    finally:
        con.close()

    runner, _, holder, label = _linux_systemd_boundary(cfg, monkeypatch)
    try:
        assert mem("service", "install", "--mem", str(mem_home / "bin" / "mem"))[0] == 0
        assert mem("service", "start")[0] == 0
        runner.calls.clear()

        code, out, err = mem("service", "upgrade", "--strict")
        assert code == 1
        assert "capture_empty_session" in out
        assert "Aborted before stopping" in err
        assert ["systemctl", "--user", "stop", label] not in runner.calls
        with MemoryClient.from_config(cfg) as client:
            assert client.query("SELECT 1")[1] == [(1,)]
    finally:
        if holder["server"] is not None:
            holder["server"].stop()


def test_upgrade_leaves_service_stopped_on_migration_failure(isolated_env, monkeypatch):
    mem, _, mem_home, port = isolated_env
    cfg = Config(home=mem_home, port=port)
    initialize_home(cfg)

    def inject_future_migration() -> None:
        con = open_direct(cfg.db_path)
        try:
            con.execute(
                "INSERT INTO schema_migrations (version, name, checksum) VALUES (?, ?, ?)",
                [9999, "future", "0" * 64],
            )
        finally:
            con.close()

    runner, _, holder, label = _linux_systemd_boundary(
        cfg, monkeypatch, on_stop=inject_future_migration
    )
    try:
        assert mem("service", "install", "--mem", str(mem_home / "bin" / "mem"))[0] == 0
        assert mem("service", "start")[0] == 0
        runner.calls.clear()

        code, _, err = mem("service", "upgrade")
        assert code == 1
        assert ["systemctl", "--user", "stop", label] in runner.calls
        assert ["systemctl", "--user", "start", label] not in runner.calls
        assert "9999" in err
        assert "left stopped" in err
        assert "migrate --status" in err
        assert "audit check --direct" in err
    finally:
        if holder["server"] is not None:
            holder["server"].stop()


def test_upgrade_fails_when_smoke_fails(isolated_env, monkeypatch):
    mem, _, mem_home, port = isolated_env
    cfg = Config(home=mem_home, port=port)
    initialize_home(cfg)

    starts = 0

    def start_handler(state: dict[str, Any], holder: dict[str, MemoryServer | None]) -> None:
        nonlocal starts
        starts += 1
        if starts == 1:
            srv = MemoryServer(cfg, export_interval_hours=0)
            srv.start()
            holder["server"] = srv
        # Second start (during upgrade) reports unit active without listening on the port.
        state["active"] = True
        state["pid"] = 5555

    runner, _, holder, label = _linux_systemd_boundary(cfg, monkeypatch, on_start=start_handler)

    now_clock = [0.0]
    sleeps: list[float] = []
    monkeypatch.setattr(service.time, "monotonic", lambda: now_clock[0])

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now_clock[0] += 6.0

    monkeypatch.setattr(service.time, "sleep", fake_sleep)

    try:
        assert mem("service", "install", "--mem", str(mem_home / "bin" / "mem"))[0] == 0
        assert mem("service", "start")[0] == 0
        runner.calls.clear()

        code, _, err = mem("service", "upgrade")
        assert code == 1
        assert "live smoke check failed" in err
        assert len(sleeps) >= 1
        assert ["systemctl", "--user", "stop", label] in runner.calls
        assert ["systemctl", "--user", "start", label] in runner.calls
    finally:
        if holder["server"] is not None:
            holder["server"].stop()


# --- Edge cases ---


def test_service_cli_edge_cases_uninitialized_missing_unit_and_follow(isolated_env, monkeypatch):
    mem, _, mem_home, port = isolated_env
    cfg = Config(home=mem_home, port=port)
    _, state, _, _ = _linux_systemd_boundary(cfg, monkeypatch, start_server_on_start=False)

    for action in ("start", "restart"):
        code, _, err = mem("service", action)
        assert code == 1
        assert "Service unit not installed" in err

    code, out, err = mem("service", "install", "--mem", str(mem_home / "bin" / "mem"))
    assert code == 0
    assert "installed" in out
    assert "warning: no database at" in err
    assert "mem init" in err

    initialize_home(cfg)
    state["active"] = True
    state["pid"] = 4242

    code, out, err = mem("service", "status")
    assert code == 0, err
    assert "running    yes (pid 4242)" in out

    log_file = mem_home / "serve.log"
    log_file.write_text("first\nsecond\nthird\n", encoding="utf-8")

    def stop_follow(_seconds: float) -> None:
        raise KeyboardInterrupt

    with monkeypatch.context() as mp:
        mp.setattr(service.time, "sleep", stop_follow)
        code, out, err = mem("service", "logs", "--follow", "--lines", "2")
        assert code == 0, err
        assert out == "second\nthird\n"
