"""`mem service`: install, control, inspect, and upgrade the user `mem serve` OS service.

Supports macOS (`launchd` LaunchAgents) and Linux (`systemd --user` units).
Registered on the main app from cli.py.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import plistlib
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

import duckdb
import typer

from . import audit, smoke
from .config import DEFAULT_HOME, DEFAULT_PORT, Config, ConfigError, command_config
from .db import AgentMemoryError, MemoryClient, migrate, open_direct
from .log_rotation import DEFAULT_LOG_BACKUP_COUNT, DEFAULT_LOG_MAX_BYTES, backup_log_path

service_app = typer.Typer(
    help="Install, control, inspect, and safely upgrade the `mem serve` OS service.",
    no_args_is_help=True,
)

PlatformName = Literal["darwin", "linux", "unsupported"]
ManagerName = Literal["launchd", "systemd"] | None

DEFAULT_MACOS_LABEL = "com.agent-memory.serve"
DEFAULT_LINUX_LABEL = "agent-memory.service"
THROTTLE_SECONDS = 30
EXIT_TIMEOUT_SECONDS = 30
DEFAULT_LOG_LINES = 50
_STOP_WAIT_SECONDS = 30.0
_STOP_POLL_SECONDS = 0.25
_SMOKE_WAIT_SECONDS = 10.0
_SMOKE_POLL_SECONDS = 0.25
_LOG_POLL_SECONDS = 0.25

_LAUNCHCTL_PID_RE = re.compile(r"^\s*pid\s*=\s*(\d+)\s*$", re.MULTILINE)
_LAUNCHCTL_STATE_RE = re.compile(r"^\s*state\s*=\s*(.+?)\s*$", re.MULTILINE)
_SYSTEMD_SPECIAL_CHARS = frozenset(" \t\"'\\$;|&<>()*?[]")


class ServiceError(AgentMemoryError):
    """`mem service` could not complete the requested operation."""


@dataclass(frozen=True)
class ServiceStatus:
    platform: PlatformName
    manager: ManagerName
    label: str | None
    unit_path: str | None
    installed: bool
    running: bool
    pid: int | None
    mem: str | None
    home: str
    port: int
    log_path: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class _RuntimeState:
    loaded: bool
    running: bool
    pid: int | None


@dataclass(frozen=True)
class _UnitInfo:
    mem: str | None = None
    home: str | None = None
    port: int | None = None


def _platform() -> tuple[PlatformName, ManagerName]:
    if sys.platform == "darwin":
        return "darwin", "launchd"
    if sys.platform.startswith("linux"):
        return "linux", "systemd"
    return "unsupported", None


def _require_platform() -> tuple[PlatformName, ManagerName]:
    plat, manager = _platform()
    if manager is None:
        raise ServiceError(
            f"Unsupported platform {sys.platform!r}; `mem service` supports macOS (launchd) "
            "and Linux (systemd --user)."
        )
    return plat, manager


def _resolve_home(home: Path) -> Path:
    return home.expanduser().resolve()


def _resolve_mem(given: Path | None) -> Path:
    """Resolve the `mem` executable to embed in the service unit."""
    if given is not None:
        return given.expanduser().absolute()
    beside_python = Path(sys.executable).parent / "mem"
    if beside_python.exists():
        return beside_python.absolute()
    found = shutil.which("mem")
    if found:
        return Path(found).absolute()
    return beside_python.absolute()


def _is_default_target(home: Path, port: int) -> bool:
    return _resolve_home(home) == DEFAULT_HOME.expanduser().resolve() and port == DEFAULT_PORT


def service_label(home: Path, port: int, *, platform: PlatformName | None = None) -> str | None:
    """Return canonical label for default home/port, or a scoped SHA-256 label otherwise."""
    plat = _platform()[0] if platform is None else platform
    if plat == "unsupported":
        return None
    resolved_home = _resolve_home(home)
    if _is_default_target(resolved_home, port):
        return DEFAULT_MACOS_LABEL if plat == "darwin" else DEFAULT_LINUX_LABEL
    digest = hashlib.sha256(f"{resolved_home}\0{port}".encode()).hexdigest()[:12]
    if plat == "darwin":
        return f"{DEFAULT_MACOS_LABEL}.{digest}"
    return f"agent-memory-{digest}.service"


def _xdg_config_home() -> Path:
    raw = os.environ.get("XDG_CONFIG_HOME")
    if raw:
        return Path(raw).expanduser()
    return Path.home() / ".config"


def unit_path_for(label: str, *, platform: PlatformName | None = None) -> Path:
    plat = _platform()[0] if platform is None else platform
    if plat == "darwin":
        return Path.home() / "Library" / "LaunchAgents" / f"{label}.plist"
    if plat == "linux":
        return _xdg_config_home() / "systemd" / "user" / label
    raise ServiceError("Unsupported platform; no service unit path exists.")


def _log_path(home: Path) -> Path:
    return _resolve_home(home) / "serve.log"


def _err_log_path(log_path: Path) -> Path:
    resolved = log_path.expanduser().resolve()
    return resolved.with_name(f"{resolved.stem}.err{resolved.suffix}")


def _validate_unit_value(name: str, value: str) -> None:
    if any(ch in value for ch in ("\n", "\r", "\x00")):
        raise ServiceError(f"{name} contains a newline or NUL character and cannot be written.")


# --- Unit rendering & parsing ---


def render_launchd_plist(
    *,
    label: str,
    mem_path: Path,
    home: Path,
    port: int,
    log_path: Path,
    log_max_bytes: int = DEFAULT_LOG_MAX_BYTES,
    log_backups: int = DEFAULT_LOG_BACKUP_COUNT,
) -> bytes:
    resolved_home = _resolve_home(home)
    resolved_log = log_path.expanduser().resolve()
    err_log = _err_log_path(resolved_log)
    payload: dict[str, Any] = {
        "Label": label,
        "ProgramArguments": [
            str(mem_path),
            "--home",
            str(resolved_home),
            "--port",
            str(port),
            "serve",
            "--log-file",
            str(resolved_log),
            "--log-max-bytes",
            str(log_max_bytes),
            "--log-backups",
            str(log_backups),
        ],
        "EnvironmentVariables": {
            "AGENT_MEMORY_HOME": str(resolved_home),
            "AGENT_MEMORY_PORT": str(port),
        },
        "RunAtLoad": True,
        "KeepAlive": {"SuccessfulExit": False},
        "ThrottleInterval": THROTTLE_SECONDS,
        "ExitTimeOut": EXIT_TIMEOUT_SECONDS,
        # `mem serve --log-file` owns serve.log so launchd never holds an open fd across rotation.
        "StandardOutPath": "/dev/null",
        "StandardErrorPath": str(err_log),
    }
    return plistlib.dumps(payload, fmt=plistlib.FMT_XML, sort_keys=False)


def _systemd_escape_specifiers(value: str) -> str:
    return value.replace("%", "%%")


def _systemd_quote(value: str) -> str:
    """Quote one argument for systemd ExecStart= according to systemd.syntax(5)."""
    escaped = _systemd_escape_specifiers(value)
    if not escaped or any(ch in _SYSTEMD_SPECIAL_CHARS for ch in escaped):
        inner = escaped.replace("\\", "\\\\").replace('"', '\\"').replace("$", "$$")
        return f'"{inner}"'
    return escaped


def _systemd_escape_env(value: str) -> str:
    """Escape a KEY=VALUE string for double-quoted systemd Environment=."""
    return _systemd_escape_specifiers(value).replace("\\", "\\\\").replace('"', '\\"')


def render_systemd_unit(
    *,
    mem_path: Path,
    home: Path,
    port: int,
    log_path: Path,
    log_max_bytes: int = DEFAULT_LOG_MAX_BYTES,
    log_backups: int = DEFAULT_LOG_BACKUP_COUNT,
) -> bytes:
    resolved_home = _resolve_home(home)
    resolved_log = log_path.expanduser().resolve()
    err_log = _err_log_path(resolved_log)
    for field_name, field_value in (
        ("mem path", str(mem_path)),
        ("home path", str(resolved_home)),
        ("log path", str(resolved_log)),
        ("error log path", str(err_log)),
    ):
        _validate_unit_value(field_name, field_value)

    env_home = _systemd_escape_env(f"AGENT_MEMORY_HOME={resolved_home}")
    env_port = _systemd_escape_env(f"AGENT_MEMORY_PORT={port}")
    exec_start = " ".join(
        [
            _systemd_quote(str(mem_path)),
            "--home",
            _systemd_quote(str(resolved_home)),
            "--port",
            str(port),
            "serve",
            "--log-file",
            _systemd_quote(str(resolved_log)),
            "--log-max-bytes",
            str(log_max_bytes),
            "--log-backups",
            str(log_backups),
        ]
    )
    err_target = _systemd_escape_specifiers(str(err_log))
    text = (
        "[Unit]\n"
        "Description=agent-memory Quack server\n"
        "After=network.target\n"
        "\n"
        "[Service]\n"
        "Type=simple\n"
        f'Environment="{env_home}"\n'
        f'Environment="{env_port}"\n'
        f"ExecStart={exec_start}\n"
        "Restart=on-failure\n"
        f"RestartSec={THROTTLE_SECONDS}\n"
        f"TimeoutStopSec={EXIT_TIMEOUT_SECONDS}\n"
        "StandardOutput=null\n"
        f"StandardError=append:{err_target}\n"
        "\n"
        "[Install]\n"
        "WantedBy=default.target\n"
    )
    return text.encode("utf-8")


def _extract_argv_info(argv: Sequence[str], env: dict[str, str]) -> _UnitInfo:
    mem: str | None = argv[0] if argv else None
    home: str | None = env.get("AGENT_MEMORY_HOME")
    port: int | None = None
    raw_port = env.get("AGENT_MEMORY_PORT")
    if raw_port is not None:
        try:
            port = int(raw_port)
        except ValueError:
            port = None
    idx = 1
    while idx < len(argv):
        token = argv[idx]
        if token == "--home" and idx + 1 < len(argv):
            home = argv[idx + 1]
            idx += 2
        elif token.startswith("--home="):
            home = token.split("=", 1)[1]
            idx += 1
        elif token == "--port" and idx + 1 < len(argv):
            with contextlib.suppress(ValueError):
                port = int(argv[idx + 1])
            idx += 2
        elif token.startswith("--port="):
            with contextlib.suppress(ValueError):
                port = int(token.split("=", 1)[1])
            idx += 1
        elif token == "serve":
            break
        else:
            idx += 1
    return _UnitInfo(mem=mem, home=home, port=port)


def _parse_launchd_plist(path: Path) -> _UnitInfo:
    try:
        data = plistlib.loads(path.read_bytes())
    except (OSError, plistlib.InvalidFileException):
        return _UnitInfo()
    if not isinstance(data, dict):
        return _UnitInfo()
    raw_args = data.get("ProgramArguments")
    argv = [a for a in raw_args if isinstance(a, str)] if isinstance(raw_args, list) else []
    raw_env = data.get("EnvironmentVariables")
    env = (
        {k: v for k, v in raw_env.items() if isinstance(k, str) and isinstance(v, str)}
        if isinstance(raw_env, dict)
        else {}
    )
    return _extract_argv_info(argv, env)


def _systemd_unescape_arg(value: str) -> str:
    return value.replace("$$", "$").replace("%%", "%")


def _parse_systemd_unit(path: Path) -> _UnitInfo:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return _UnitInfo()
    env: dict[str, str] = {}
    argv: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line.startswith("Environment="):
            rhs = line.split("=", 1)[1]
            try:
                parts = shlex.split(rhs)
            except ValueError:
                continue
            for item in parts:
                if "=" in item:
                    k, v = item.split("=", 1)
                    env[k] = v.replace("%%", "%")
        elif line.startswith("ExecStart="):
            rhs = line.split("=", 1)[1]
            try:
                argv = [_systemd_unescape_arg(p) for p in shlex.split(rhs)]
            except ValueError:
                argv = []
    return _extract_argv_info(argv, env)


def _write_atomic(path: Path, data: bytes, mode: int = 0o644) -> bool:
    """Write bytes atomically if changed. Returns True when the file was written."""
    try:
        if path.is_file() and path.read_bytes() == data:
            return False
    except OSError:
        pass
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.chmod(tmp_name, mode)
        os.replace(tmp_name, path)
    except Exception:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    return True


# --- Service manager commands ---


def _run(cmd: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except FileNotFoundError:
        raise ServiceError(f"Required command not found: {cmd[0]}") from None
    except OSError as exc:
        raise ServiceError(f"Failed to run {cmd[0]}: {exc}") from None
    if check and result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()
        suffix = f": {detail}" if detail else ""
        raise ServiceError(f"{' '.join(cmd)} exited with {result.returncode}{suffix}")
    return result


def _macos_domain() -> str:
    return f"gui/{os.getuid()}"


def _macos_target(label: str) -> str:
    return f"{_macos_domain()}/{label}"


def _macos_query(label: str) -> _RuntimeState:
    try:
        result = _run(["launchctl", "print", _macos_target(label)], check=False)
    except ServiceError:
        return _RuntimeState(loaded=False, running=False, pid=None)
    if result.returncode != 0:
        return _RuntimeState(loaded=False, running=False, pid=None)
    pid_match = _LAUNCHCTL_PID_RE.search(result.stdout)
    pid = int(pid_match.group(1)) if pid_match else None
    state_match = _LAUNCHCTL_STATE_RE.search(result.stdout)
    state_value = state_match.group(1).strip().lower() if state_match else ""
    running = state_value == "running" or (pid is not None and pid > 0)
    return _RuntimeState(loaded=True, running=running, pid=pid if running else None)


def _linux_query(label: str) -> _RuntimeState:
    try:
        result = _run(
            ["systemctl", "--user", "show", label, "--property=LoadState,ActiveState,MainPID"],
            check=False,
        )
    except ServiceError:
        return _RuntimeState(loaded=False, running=False, pid=None)
    if result.returncode != 0:
        return _RuntimeState(loaded=False, running=False, pid=None)
    props: dict[str, str] = {}
    for line in result.stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            props[k.strip()] = v.strip()
    loaded = props.get("LoadState", "") not in ("", "not-found")
    running = props.get("ActiveState", "") == "active"
    pid: int | None = None
    raw_pid = props.get("MainPID", "")
    if raw_pid.isdigit():
        parsed = int(raw_pid)
        if parsed > 0:
            pid = parsed
    return _RuntimeState(loaded=loaded, running=running, pid=pid if running else None)


def _query_runtime(platform: PlatformName, label: str | None) -> _RuntimeState:
    if label is None:
        return _RuntimeState(loaded=False, running=False, pid=None)
    if platform == "darwin":
        return _macos_query(label)
    if platform == "linux":
        return _linux_query(label)
    return _RuntimeState(loaded=False, running=False, pid=None)


def _ensure_home_dir(cfg: Config) -> None:
    resolved = _resolve_home(cfg.home)
    if not resolved.exists():
        resolved.mkdir(parents=True, exist_ok=True)
        os.chmod(resolved, 0o700)


def _warn_if_uninitialized(cfg: Config) -> None:
    if not cfg.db_path.exists():
        print(
            f"warning: no database at {cfg.db_path}; run `mem init` before starting the service.",
            file=sys.stderr,
        )


def _install_service(
    cfg: Config,
    mem_override: Path | None,
    *,
    log_max_bytes: int = DEFAULT_LOG_MAX_BYTES,
    log_backups: int = DEFAULT_LOG_BACKUP_COUNT,
) -> tuple[ServiceStatus, bool]:
    plat, _ = _require_platform()
    label = service_label(cfg.home, cfg.port, platform=plat)
    assert label is not None
    unit_path = unit_path_for(label, platform=plat)
    mem_path = _resolve_mem(mem_override)
    log_path = _log_path(cfg.home)

    _ensure_home_dir(cfg)
    if plat == "darwin":
        data = render_launchd_plist(
            label=label,
            mem_path=mem_path,
            home=cfg.home,
            port=cfg.port,
            log_path=log_path,
            log_max_bytes=log_max_bytes,
            log_backups=log_backups,
        )
        changed = _write_atomic(unit_path, data)
        state = _macos_query(label)
        if state.loaded and changed:
            _run(["launchctl", "bootout", _macos_target(label)])
            _run(["launchctl", "bootstrap", _macos_domain(), str(unit_path)])
        elif not state.loaded:
            _run(["launchctl", "bootstrap", _macos_domain(), str(unit_path)])
    else:
        data = render_systemd_unit(
            mem_path=mem_path,
            home=cfg.home,
            port=cfg.port,
            log_path=log_path,
            log_max_bytes=log_max_bytes,
            log_backups=log_backups,
        )
        changed = _write_atomic(unit_path, data)
        state = _linux_query(label)
        _run(["systemctl", "--user", "daemon-reload"])
        _run(["systemctl", "--user", "enable", label])
        if state.running and changed:
            _run(["systemctl", "--user", "restart", label])
    return inspect_status(cfg), changed


def _start_service(cfg: Config) -> None:
    plat, _ = _require_platform()
    label = service_label(cfg.home, cfg.port, platform=plat)
    assert label is not None
    unit_path = unit_path_for(label, platform=plat)
    if not unit_path.is_file():
        raise ServiceError(
            f"Service unit not installed at {unit_path}. Run `mem service install` first."
        )
    if plat == "darwin":
        state = _macos_query(label)
        if not state.loaded:
            _run(["launchctl", "bootstrap", _macos_domain(), str(unit_path)])
        else:
            _run(["launchctl", "kickstart", _macos_target(label)])
    else:
        _run(["systemctl", "--user", "start", label])


def _stop_service(cfg: Config) -> bool:
    """Stop the service if loaded/running. Returns True if a stop command ran."""
    plat, _ = _require_platform()
    label = service_label(cfg.home, cfg.port, platform=plat)
    assert label is not None
    if plat == "darwin":
        state = _macos_query(label)
        if not state.loaded:
            return False
        _run(["launchctl", "bootout", _macos_target(label)])
        return True
    state = _linux_query(label)
    if not state.running:
        return False
    _run(["systemctl", "--user", "stop", label])
    return True


def _restart_service(cfg: Config) -> None:
    plat, _ = _require_platform()
    label = service_label(cfg.home, cfg.port, platform=plat)
    assert label is not None
    unit_path = unit_path_for(label, platform=plat)
    if not unit_path.is_file():
        raise ServiceError(
            f"Service unit not installed at {unit_path}. Run `mem service install` first."
        )
    if plat == "darwin":
        state = _macos_query(label)
        if state.loaded:
            _run(["launchctl", "kickstart", "-k", _macos_target(label)])
        else:
            _run(["launchctl", "bootstrap", _macos_domain(), str(unit_path)])
    else:
        _run(["systemctl", "--user", "restart", label])


def _uninstall_service(cfg: Config) -> tuple[Path, bool]:
    """Stop, disable, and remove the managed unit file. Returns (unit_path, removed)."""
    plat, _ = _require_platform()
    label = service_label(cfg.home, cfg.port, platform=plat)
    assert label is not None
    unit_path = unit_path_for(label, platform=plat)

    if plat == "darwin":
        state = _macos_query(label)
        if state.loaded:
            _run(["launchctl", "bootout", _macos_target(label)])
        removed = unit_path.exists() or unit_path.is_symlink()
        if removed:
            unit_path.unlink()
        return unit_path, removed

    state = _linux_query(label)
    if state.running:
        _run(["systemctl", "--user", "stop", label])
    if unit_path.exists() or unit_path.is_symlink() or state.loaded:
        _run(["systemctl", "--user", "disable", label], check=False)
    removed = unit_path.exists() or unit_path.is_symlink()
    if removed:
        unit_path.unlink()
        _run(["systemctl", "--user", "daemon-reload"])
    return unit_path, removed


def inspect_status(cfg: Config) -> ServiceStatus:
    plat, manager = _platform()
    resolved_home = _resolve_home(cfg.home)
    log_path = _log_path(resolved_home)
    default_mem = str(_resolve_mem(None))

    if manager is None:
        return ServiceStatus(
            platform="unsupported",
            manager=None,
            label=None,
            unit_path=None,
            installed=False,
            running=False,
            pid=None,
            mem=default_mem,
            home=str(resolved_home),
            port=cfg.port,
            log_path=str(log_path),
        )

    label = service_label(resolved_home, cfg.port, platform=plat)
    assert label is not None
    unit_path = unit_path_for(label, platform=plat)
    installed = unit_path.is_file()
    info = _UnitInfo()
    if installed:
        info = (
            _parse_launchd_plist(unit_path) if plat == "darwin" else _parse_systemd_unit(unit_path)
        )
    runtime = _query_runtime(plat, label)
    reported_home = _resolve_home(Path(info.home)) if info.home else resolved_home
    reported_port = info.port if info.port is not None else cfg.port
    reported_mem = info.mem if info.mem else default_mem
    return ServiceStatus(
        platform=plat,
        manager=manager,
        label=label,
        unit_path=str(unit_path),
        installed=installed,
        running=runtime.running,
        pid=runtime.pid,
        mem=reported_mem,
        home=str(reported_home),
        port=reported_port,
        log_path=str(_log_path(reported_home)),
    )


def _print_status(status: ServiceStatus) -> None:
    running_text = "yes" if status.running else "no"
    if status.running and status.pid is not None:
        running_text = f"yes (pid {status.pid})"
    print(f"platform   {status.platform}")
    print(f"manager    {status.manager or 'none'}")
    print(f"label      {status.label or 'none'}")
    print(f"unit       {status.unit_path or 'none'}")
    print(f"installed  {'yes' if status.installed else 'no'}")
    print(f"running    {running_text}")
    print(f"mem        {status.mem or 'none'}")
    print(f"home       {status.home}")
    print(f"port       {status.port}")
    print(f"log        {status.log_path}")


# --- Log reading ---


def _read_last_lines(path: Path, lines: int) -> list[str]:
    if lines <= 0:
        return []
    collected: list[str] = []
    # Walk from newest file to rotated backups only when the active log is shorter than `lines`.
    candidates: list[Path] = [path]
    idx = 1
    while True:
        backup = backup_log_path(path, idx)
        if not backup.is_file():
            break
        candidates.append(backup)
        idx += 1
    for candidate in candidates:
        remaining = lines - len(collected)
        if remaining <= 0:
            break
        with candidate.open("r", encoding="utf-8", errors="replace") as fh:
            chunk = list(deque(fh, maxlen=remaining))
        collected = chunk + collected
    return collected


def _follow_log(path: Path, lines: int) -> None:
    initial = _read_last_lines(path, lines)
    if initial:
        sys.stdout.write("".join(initial))
        sys.stdout.flush()
    stat = path.stat()
    inode = stat.st_ino
    pos = stat.st_size
    try:
        while True:
            try:
                stat = path.stat()
            except FileNotFoundError:
                time.sleep(_LOG_POLL_SECONDS)
                continue
            if stat.st_ino != inode or stat.st_size < pos:
                inode = stat.st_ino
                pos = 0
            if stat.st_size > pos:
                with path.open("r", encoding="utf-8", errors="replace") as fh:
                    fh.seek(pos)
                    chunk = fh.read()
                    pos = fh.tell()
                if chunk:
                    sys.stdout.write(chunk)
                    sys.stdout.flush()
            time.sleep(_LOG_POLL_SECONDS)
    except KeyboardInterrupt:
        return


# --- Upgrade helpers ---


def _print_audit_report(report: audit.AuditReport) -> None:
    counts = report.to_dict()["summary"]
    print(f"audit: {report.status} ({counts['errors']} errors, {counts['warnings']} warnings)")
    for finding in report.findings:
        related = f" related={','.join(finding.related_ids)}" if finding.related_ids else ""
        print(
            f"{finding.severity}: {finding.code} {finding.entity_type}={finding.entity_id}{related}"
        )


def _run_audit_preflight(cfg: Config, *, service_running: bool) -> audit.AuditReport:
    try:
        if service_running:
            with MemoryClient.from_config(cfg) as client:
                return audit.check(client)
        con = open_direct(cfg.db_path, read_only=True)
        try:
            return audit.check(con)
        finally:
            con.close()
    except (AgentMemoryError, ConfigError, duckdb.Error, OSError, ValueError, TypeError):
        return audit.read_failure()


def _wait_for_stop(cfg: Config) -> None:
    deadline = time.monotonic() + _STOP_WAIT_SECONDS
    while time.monotonic() < deadline:
        if not inspect_status(cfg).running:
            return
        time.sleep(_STOP_POLL_SECONDS)


def _run_smoke_with_retry(cfg: Config) -> list[smoke.Check]:
    deadline = time.monotonic() + _SMOKE_WAIT_SECONDS
    while True:
        try:
            return smoke.run_live(cfg)
        except (AgentMemoryError, ConfigError, duckdb.Error, OSError):
            if time.monotonic() >= deadline:
                raise
            time.sleep(_SMOKE_POLL_SECONDS)


def _print_recovery_guidance(cfg: Config, exc: Exception) -> None:
    prefix = f"mem --home {shlex.quote(str(_resolve_home(cfg.home)))} --port {cfg.port}"
    print(f"migration failed: {type(exc).__name__}: {exc}", file=sys.stderr)
    print(
        "The service has been left stopped to avoid running against an unmigrated database.",
        file=sys.stderr,
    )
    print("Recovery steps:", file=sys.stderr)
    print(f"  1. Inspect status:  {prefix} migrate --status", file=sys.stderr)
    print(f"  2. Run read-only:   {prefix} audit check --direct", file=sys.stderr)
    print(
        "  3. Restore a consistent backup (database and blobs) with its matching version if needed."
        " Do not delete the home or run reverse migrations.",
        file=sys.stderr,
    )
    print(f"  4. After fixing:    {prefix} service start", file=sys.stderr)


# --- CLI commands ---


MEM = Annotated[
    Path | None,
    typer.Option("--mem", help="Path to the `mem` executable to run in the service unit."),
]


@service_app.command()
def install(
    ctx: typer.Context,
    mem: MEM = None,
    log_max_bytes: Annotated[
        int,
        typer.Option(
            "--log-max-bytes",
            min=0,
            help="Rotate serve.log after this many bytes; 0 disables rotation.",
        ),
    ] = DEFAULT_LOG_MAX_BYTES,
    log_backups: Annotated[
        int,
        typer.Option(
            "--log-backups",
            min=0,
            help="Rotated serve.log backup files to keep (serve.log.1 .. serve.log.N).",
        ),
    ] = DEFAULT_LOG_BACKUP_COUNT,
) -> None:
    """Render and install the user service unit for `mem serve`."""
    cfg = command_config(ctx)
    status, changed = _install_service(
        cfg, mem, log_max_bytes=log_max_bytes, log_backups=log_backups
    )
    verb = "installed" if changed else "already up to date"
    print(f"{verb} {status.label} ({status.unit_path})")
    print(f"  mem   {status.mem}")
    print(f"  home  {status.home}")
    print(f"  port  {status.port}")
    print(f"  log   {status.log_path}")
    if status.manager == "systemd" and not status.running:
        print("Next: mem service start")
    _warn_if_uninitialized(cfg)


@service_app.command()
def start(ctx: typer.Context) -> None:
    """Start the installed `mem serve` user service."""
    cfg = command_config(ctx)
    _start_service(cfg)
    status = inspect_status(cfg)
    print(f"started {status.label}")


@service_app.command()
def stop(ctx: typer.Context) -> None:
    """Stop the running `mem serve` user service."""
    cfg = command_config(ctx)
    stopped = _stop_service(cfg)
    label = service_label(cfg.home, cfg.port)
    print(f"stopped {label}" if stopped else f"{label} is not running")


@service_app.command()
def restart(ctx: typer.Context) -> None:
    """Restart the installed `mem serve` user service."""
    cfg = command_config(ctx)
    _restart_service(cfg)
    status = inspect_status(cfg)
    print(f"restarted {status.label}")


@service_app.command()
def status(
    ctx: typer.Context,
    as_json: Annotated[bool, typer.Option("--json", help="Print service status as JSON.")] = False,
) -> None:
    """Report installation state, running state, PID, paths, and configuration."""
    cfg = command_config(ctx)
    current = inspect_status(cfg)
    if as_json:
        print(json.dumps(current.to_dict(), indent=2))
    else:
        _print_status(current)


@service_app.command()
def logs(
    ctx: typer.Context,
    lines: Annotated[
        int, typer.Option("--lines", "-n", min=1, help="Number of trailing lines to show.")
    ] = DEFAULT_LOG_LINES,
    follow: Annotated[
        bool, typer.Option("--follow", "-f", help="Continue streaming new lines until Ctrl-C.")
    ] = False,
) -> None:
    """Show or follow `<home>/serve.log`."""
    cfg = command_config(ctx)
    log_path = _log_path(cfg.home)
    if not log_path.is_file():
        err_log = _err_log_path(log_path)
        hint = f" Startup errors (if any) are in {err_log}." if err_log.is_file() else ""
        raise ServiceError(f"No log file at {log_path}.{hint}")
    if follow:
        _follow_log(log_path, lines)
        return
    sys.stdout.write("".join(_read_last_lines(log_path, lines)))
    sys.stdout.flush()


@service_app.command()
def uninstall(ctx: typer.Context) -> None:
    """Stop and remove the managed service unit without touching the ledger or token."""
    cfg = command_config(ctx)
    unit_path, removed = _uninstall_service(cfg)
    if removed:
        print(f"removed {unit_path} (ledger and token untouched)")
    else:
        print(f"not installed ({unit_path})")


@service_app.command()
def upgrade(
    ctx: typer.Context,
    strict: Annotated[
        bool, typer.Option("--strict", help="Abort if `audit check` reports any warning.")
    ] = False,
) -> None:
    """Safely audit, stop, migrate, restart, and verify the managed `mem serve` service."""
    cfg = command_config(ctx)
    initial = inspect_status(cfg)

    print("1/5  running read-only audit check...")
    report = _run_audit_preflight(cfg, service_running=initial.running)
    _print_audit_report(report)
    audit_code = report.exit_code(strict=strict)
    if audit_code:
        print("Aborted before stopping the service.", file=sys.stderr)
        raise typer.Exit(audit_code)

    print("2/5  stopping service...")
    if initial.manager is not None and (initial.installed or initial.running):
        stopped = _stop_service(cfg)
        if stopped:
            _wait_for_stop(cfg)
            print(f"stopped {initial.label}")
        else:
            print(f"{initial.label} was not running")
    else:
        print("no managed service installed; skipping stop")

    print("3/5  applying pending migrations...")
    try:
        con = open_direct(cfg.db_path, read_only=False)
        try:
            done = migrate(con)
        finally:
            con.close()
    except (AgentMemoryError, ConfigError, duckdb.Error, OSError) as exc:
        _print_recovery_guidance(cfg, exc)
        raise typer.Exit(1) from None
    print("applied: " + (", ".join(m.label for m in done) or "nothing to do"))

    if not (initial.manager is not None and (initial.installed or initial.running)):
        print("4/5  no managed service installed; skipping restart")
        print("5/5  skipping live smoke check (service is not managed)")
        return

    print("4/5  restarting service...")
    _start_service(cfg)
    print(f"started {initial.label}")

    print("5/5  verifying with live smoke check...")
    try:
        checks = _run_smoke_with_retry(cfg)
    except (AgentMemoryError, ConfigError, duckdb.Error, OSError) as exc:
        print(f"live smoke check failed: {exc}", file=sys.stderr)
        raise typer.Exit(1) from None
    width = max(len(c.name) for c in checks)
    for c in checks:
        print(f"{'PASS' if c.ok else 'FAIL'}  {c.name:<{width}}  {c.detail}")
    failed = sum(not c.ok for c in checks)
    print(f"\n{len(checks) - failed}/{len(checks)} checks passed")
    if failed:
        raise typer.Exit(1)
