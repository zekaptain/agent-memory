from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest
import typer

from agent_memory.cli import app
from agent_memory.config import Config, ConfigError, RootOptions, command_config, load_config


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for var in ("AGENT_MEMORY_HOME", "AGENT_MEMORY_HOST", "AGENT_MEMORY_PORT"):
        monkeypatch.delenv(var, raising=False)


def test_load_config_precedence_and_uri_formatting(monkeypatch, tmp_path):
    cfg = load_config()
    assert cfg.home == Path("~/.agent-memory").expanduser()
    assert cfg.uri == "quack:localhost:9494"
    assert cfg.db_path == cfg.home / "memory.duckdb"

    with monkeypatch.context() as mp:
        mp.setenv("AGENT_MEMORY_HOME", str(tmp_path))
        mp.setenv("AGENT_MEMORY_HOST", "127.0.0.1")
        mp.setenv("AGENT_MEMORY_PORT", "9999")
        env_cfg = load_config()
        assert (env_cfg.home, env_cfg.uri) == (tmp_path, "quack:127.0.0.1:9999")

    with monkeypatch.context() as mp:
        mp.setenv("AGENT_MEMORY_HOME", "/nope")
        mp.setenv("AGENT_MEMORY_PORT", "1")
        arg_cfg = load_config(home=tmp_path, port=1234)
        assert (arg_cfg.home, arg_cfg.port) == (tmp_path, 1234)

    with monkeypatch.context() as mp:
        mp.setenv("AGENT_MEMORY_HOST", "::1")
        assert load_config().uri == "quack:[::1]:9494"


def test_load_config_rejects_non_local_hosts_and_bad_port(monkeypatch):
    for host in ("0.0.0.0", "example.com", "192.168.1.5"):
        with monkeypatch.context() as mp:
            mp.setenv("AGENT_MEMORY_HOST", host)
            with pytest.raises(ConfigError, match="not a local address"):
                load_config()

    with monkeypatch.context() as mp:
        mp.setenv("AGENT_MEMORY_PORT", "ninety")
        with pytest.raises(ConfigError, match="not a port number"):
            load_config()


def context(obj: object) -> typer.Context:
    return typer.Context(typer.main.get_command(app), obj=obj)


def test_command_config_requires_and_applies_root_options(monkeypatch, tmp_path):
    with monkeypatch.context() as mp:
        mp.setenv("AGENT_MEMORY_HOME", "/nope")
        mp.setenv("AGENT_MEMORY_PORT", "1")
        cfg = command_config(context(RootOptions(home=tmp_path, port=1234)))
        assert (cfg.home, cfg.port) == (tmp_path, 1234)
        assert command_config(context(RootOptions())).home == Path("/nope")

    with pytest.raises(RuntimeError, match="root callback did not run"):
        command_config(context(None))


def test_private_home_permissions_and_token_validation(cfg, tmp_path):
    assert stat.S_IMODE(cfg.home.stat().st_mode) == 0o700
    assert stat.S_IMODE(cfg.token_path.stat().st_mode) == 0o600
    for directory in (cfg.export_dir, cfg.spool_dir, cfg.blob_dir):
        assert directory.is_dir()

    token_home = tmp_path / "token-checks"
    token_home.mkdir()
    token_cfg = Config(home=token_home)
    with pytest.raises(ConfigError, match="mem init"):
        token_cfg.read_token()
    token_cfg.token_path.write_text("short\n")
    os.chmod(token_cfg.token_path, 0o600)
    with pytest.raises(ConfigError, match="valid token"):
        token_cfg.read_token()
    token_cfg.token_path.write_text("x" * 40 + "\n")
    assert token_cfg.read_token() == "x" * 40
    os.chmod(token_cfg.token_path, 0o644)
    with pytest.raises(ConfigError, match="chmod 600"):
        token_cfg.read_token()
