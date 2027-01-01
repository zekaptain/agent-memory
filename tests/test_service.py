"""Tests for `mem service` OS service lifecycle management (macOS launchd & Linux systemd)."""

from __future__ import annotations

import json
import plistlib
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from agent_memory import audit, service, smoke
from agent_memory.config import DEFAULT_PORT, Config
from agent_memory.db import AgentMemoryError, initialize_home
from agent_memory.smoke import free_port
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


def test_service_help_and_subcommands(isolated_env):
    mem, *_ = isolated_env
    code, out, _ = mem("--help")
    assert code == 0
    assert "service" in out

    code, out, _ = mem("service", "--help")
    assert code == 0
    for sub in ("install", "start", "stop", "restart", "status", "logs", "uninstall", "upgrade"):
        assert sub in out


def test_service_subcommand_help_works_with_bad_env(isolated_env, monkeypatch):
    mem, *_ = isolated_env
    monkeypatch.setenv("AGENT_MEMORY_HOST", "example.com")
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


def test_launchd_plist_rendering_and_escaping(tmp_path: Path):
    home = tmp_path / "home & <dev> '1'"
    home.mkdir()
    mem_bin = tmp_path / "bin dir" / "mem"
    log = home / "serve.log"
    data = service.render_launchd_plist(
        label="com.agent-memory.serve.abc123",
        mem_path=mem_bin,
        home=home,
        port=9555,
        log_path=log,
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
    ]
    assert parsed["EnvironmentVariables"] == {
        "AGENT_MEMORY_HOME": str(home.resolve()),
        "AGENT_MEMORY_PORT": "9555",
    }
    assert parsed["RunAtLoad"] is True
    assert parsed["KeepAlive"] == {"SuccessfulExit": False}
    assert parsed["ThrottleInterval"] == 30
    assert parsed["ExitTimeOut"] == 30
    assert parsed["StandardOutPath"] == str(log.resolve())
    assert parsed["StandardErrorPath"] == str(log.resolve())

    plist_file = tmp_path / "test.plist"
    plist_file.write_bytes(data)
    info = service._parse_launchd_plist(plist_file)
    assert info.mem == str(mem_bin)
    assert info.home == str(home.resolve())
    assert info.port == 9555


def test_launchd_parses_legacy_plist(tmp_path: Path):
    legacy = plistlib.dumps(
        {
            "Label": "com.agent-memory.serve",
            "ProgramArguments": ["/opt/homebrew/bin/mem", "serve"],
            "EnvironmentVariables": {"AGENT_MEMORY_HOME": str(tmp_path / "h")},
        }
    )
    plist_file = tmp_path / "legacy.plist"
    plist_file.write_bytes(legacy)
    info = service._parse_launchd_plist(plist_file)
    assert info.mem == "/opt/homebrew/bin/mem"
    assert info.home == str(tmp_path / "h")
    assert info.port is None


def test_systemd_unit_rendering_and_escaping(tmp_path: Path):
    home = tmp_path / 'my home "100%" $dir'
    home.mkdir()
    mem_bin = tmp_path / "path with space" / "mem"
    log = home / "serve.log"
    raw = service.render_systemd_unit(
        mem_path=mem_bin,
        home=home,
        port=9666,
        log_path=log,
    )
    text = raw.decode("utf-8")
    assert "Restart=on-failure\n" in text
    assert "RestartSec=30\n" in text
    assert "TimeoutStopSec=30\n" in text
    assert "100%%" in text
    assert "$$dir" in text
    assert f"StandardOutput=append:{str(log.resolve()).replace('%', '%%')}\n" in text
    assert f"StandardError=append:{str(log.resolve()).replace('%', '%%')}\n" in text
    assert "WantedBy=default.target\n" in text

    unit_file = tmp_path / "agent-memory.service"
    unit_file.write_bytes(raw)
    info = service._parse_systemd_unit(unit_file)
    assert info.mem == str(mem_bin)
    assert info.home == str(home.resolve())
    assert info.port == 9666


def test_systemd_unit_rejects_newline_in_path(tmp_path: Path):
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
    log_file = mem_home / "serve.log"
    log_file.write_text("".join(f"line {i}\n" for i in range(1, 11)))

    code, out, err = mem("service", "logs", "--lines", "3")
    assert code == 0, err
    assert out == "line 8\nline 9\nline 10\n"

    log_file.write_text("")
    code, out, err = mem("service", "logs", "--lines", "5")
    assert code == 0, err
    assert out == ""


# --- Upgrade ---


def _make_running_status(cfg: Config) -> service.ServiceStatus:
    return service.ServiceStatus(
        platform="linux",
        manager="systemd",
        label="agent-memory-test.service",
        unit_path="/tmp/agent-memory-test.service",
        installed=True,
        running=True,
        pid=9999,
        mem="/usr/bin/mem",
        home=str(cfg.home.resolve()),
        port=cfg.port,
        log_path=str(cfg.home.resolve() / "serve.log"),
    )


def test_upgrade_healthy_path_order(isolated_env, monkeypatch):
    mem, _, mem_home, port = isolated_env
    cfg = Config(home=mem_home, port=port)
    initialize_home(cfg)

    steps: list[str] = []
    monkeypatch.setattr(service, "inspect_status", lambda _: _make_running_status(cfg))

    def fake_audit(c: Config, *, service_running: bool) -> audit.AuditReport:
        assert service_running is True
        steps.append("audit")
        return audit.AuditReport()

    def fake_stop(c: Config) -> bool:
        steps.append("stop")
        return True

    def fake_migrate(con) -> list[Any]:
        steps.append("migrate")
        return []

    def fake_start(c: Config) -> None:
        steps.append("start")

    def fake_smoke(c: Config) -> list[smoke.Check]:
        steps.append("smoke")
        return [smoke.Check("ping", True, "ok")]

    monkeypatch.setattr(service, "_run_audit_preflight", fake_audit)
    monkeypatch.setattr(service, "_stop_service", fake_stop)
    monkeypatch.setattr(service, "_wait_for_stop", lambda _: None)
    monkeypatch.setattr(service, "migrate", fake_migrate)
    monkeypatch.setattr(service, "_start_service", fake_start)
    monkeypatch.setattr(service, "_run_smoke_with_retry", fake_smoke)

    code, out, err = mem("service", "upgrade")
    assert code == 0, err
    assert steps == ["audit", "stop", "migrate", "start", "smoke"]
    assert "1/1 checks passed" in out


def test_upgrade_aborts_before_stop_on_audit_failure(isolated_env, monkeypatch):
    mem, _, mem_home, port = isolated_env
    cfg = Config(home=mem_home, port=port)
    initialize_home(cfg)

    monkeypatch.setattr(service, "inspect_status", lambda _: _make_running_status(cfg))
    monkeypatch.setattr(
        service,
        "_run_audit_preflight",
        lambda *a, **kw: audit.AuditReport(
            findings=(audit.Finding("broken_edge", "memory", "m1", severity="error"),)
        ),
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("must not be called after audit failure")

    monkeypatch.setattr(service, "_stop_service", forbidden)
    monkeypatch.setattr(service, "migrate", forbidden)
    monkeypatch.setattr(service, "_start_service", forbidden)
    monkeypatch.setattr(service, "_run_smoke_with_retry", forbidden)

    code, out, err = mem("service", "upgrade")
    assert code == 1
    assert "broken_edge" in out
    assert "Aborted before stopping" in err


def test_upgrade_strict_aborts_on_warning(isolated_env, monkeypatch):
    mem, _, mem_home, port = isolated_env
    cfg = Config(home=mem_home, port=port)
    initialize_home(cfg)

    monkeypatch.setattr(service, "inspect_status", lambda _: _make_running_status(cfg))
    monkeypatch.setattr(
        service,
        "_run_audit_preflight",
        lambda *a, **kw: audit.AuditReport(
            findings=(audit.Finding("partial_capture", "session", "s1", severity="warning"),)
        ),
    )
    monkeypatch.setattr(
        service, "_stop_service", lambda _: (_ for _ in ()).throw(AssertionError("stopped!"))
    )

    code, out, err = mem("service", "upgrade", "--strict")
    assert code == 1
    assert "partial_capture" in out
    assert "Aborted before stopping" in err


def test_upgrade_leaves_service_stopped_on_migration_failure(isolated_env, monkeypatch):
    mem, _, mem_home, port = isolated_env
    cfg = Config(home=mem_home, port=port)
    initialize_home(cfg)

    events: list[str] = []
    monkeypatch.setattr(service, "inspect_status", lambda _: _make_running_status(cfg))
    monkeypatch.setattr(service, "_run_audit_preflight", lambda *a, **kw: audit.AuditReport())
    monkeypatch.setattr(service, "_stop_service", lambda _: events.append("stop") or True)
    monkeypatch.setattr(service, "_wait_for_stop", lambda _: None)

    def failing_migrate(con):
        events.append("migrate")
        raise AgentMemoryError("schema mismatch")

    monkeypatch.setattr(service, "migrate", failing_migrate)
    monkeypatch.setattr(
        service,
        "_start_service",
        lambda _: (_ for _ in ()).throw(AssertionError("must not restart after failed migration")),
    )
    monkeypatch.setattr(
        service,
        "_run_smoke_with_retry",
        lambda _: (_ for _ in ()).throw(AssertionError("must not smoke after failed migration")),
    )

    code, _, err = mem("service", "upgrade")
    assert code == 1
    assert events == ["stop", "migrate"]
    assert "left stopped" in err
    assert "migrate --status" in err
    assert "audit check --direct" in err


def test_upgrade_fails_when_smoke_fails(isolated_env, monkeypatch):
    mem, _, mem_home, port = isolated_env
    cfg = Config(home=mem_home, port=port)
    initialize_home(cfg)

    monkeypatch.setattr(service, "inspect_status", lambda _: _make_running_status(cfg))
    monkeypatch.setattr(service, "_run_audit_preflight", lambda *a, **kw: audit.AuditReport())
    monkeypatch.setattr(service, "_stop_service", lambda _: True)
    monkeypatch.setattr(service, "_wait_for_stop", lambda _: None)
    monkeypatch.setattr(service, "_start_service", lambda _: None)
    monkeypatch.setattr(
        service,
        "_run_smoke_with_retry",
        lambda _: [smoke.Check("ping", False, "connection refused")],
    )

    code, out, _ = mem("service", "upgrade")
    assert code == 1
    assert "FAIL" in out
    assert "0/1 checks passed" in out


def test_upgrade_without_installed_service_uses_direct_audit_and_migrate(isolated_env, monkeypatch):
    mem, _, mem_home, port = isolated_env
    cfg = Config(home=mem_home, port=port)
    initialize_home(cfg)

    monkeypatch.setattr(
        service,
        "inspect_status",
        lambda _: service.ServiceStatus(
            platform="linux",
            manager="systemd",
            label="agent-memory-test.service",
            unit_path="/tmp/missing.service",
            installed=False,
            running=False,
            pid=None,
            mem="/usr/bin/mem",
            home=str(cfg.home.resolve()),
            port=cfg.port,
            log_path=str(cfg.home.resolve() / "serve.log"),
        ),
    )

    code, out, err = mem("service", "upgrade")
    assert code == 0, err
    assert "audit: clean" in out
    assert "skipping stop" in out
    assert "applied: nothing to do" in out
    assert "skipping restart" in out
    assert "skipping live smoke check" in out
