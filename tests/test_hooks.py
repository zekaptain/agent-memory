"""`mem hooks`: mem's capture command in Droid's hooks file, and nothing else in it changed."""

from __future__ import annotations

import json
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from agent_memory.capture.spool import Spool
from agent_memory.hooks import runs_context, runs_event, runs_hook
from agent_memory.smoke import free_port
from tests.test_cli import Mem

# The hook events at which Droid's adapter records something or reads the transcript.
EVENTS = [
    "SessionStart",
    "SessionEnd",
    "UserPromptSubmit",
    "PreCompact",
    "Notification",
    "Stop",
]
THIS_MEM = Path(sys.executable).parent / "mem"


@pytest.fixture
def mem(tmp_path, capsys, monkeypatch) -> Mem:
    for var in ("AGENT_MEMORY_HOME", "AGENT_MEMORY_HOST", "AGENT_MEMORY_PORT"):
        monkeypatch.delenv(var, raising=False)
    return Mem(home=tmp_path / "home", port=free_port(), capsys=capsys)


@pytest.fixture
def hooks_file(tmp_path) -> Path:
    factory = tmp_path / "factory"
    factory.mkdir()
    return factory / "hooks.json"


def theirs() -> dict:
    """Hooks someone else wrote, in the shapes Droid's file takes."""
    return {
        "SessionStart": [
            {"hooks": [{"type": "command", "command": "/usr/local/bin/probe.py", "timeout": 5}]}
        ],
        "PreToolUse": [
            {
                "matcher": "Execute",
                "commandRegex": "^git ",
                "hooks": [{"type": "command", "command": "/usr/local/bin/audit.sh"}],
            }
        ],
        "UserPromptSubmit": [],
    }


def hook(command: str) -> dict:
    return {"hooks": [{"type": "command", "command": command}]}


def capture(mem: Mem, *flags: str) -> str:
    """The command `mem hooks install` writes for this home and port."""
    words = [str(THIS_MEM), "--home", str(mem.home), "--port", str(mem.port)]
    return shlex.join([*words, "event", "--harness", "droid", *flags])


def context_cmd(mem: Mem, *flags: str) -> str:
    """The command `mem hooks install --session-start-context` writes for this home and port."""
    words = [str(THIS_MEM), "--home", str(mem.home), "--port", str(mem.port)]
    return shlex.join([*words, "context", "--from-hook", "--agent", "factory-droid", *flags])


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def test_install_fresh_hooks_and_warnings(mem, hooks_file, down_cfg, monkeypatch):
    code, out, err = mem("hooks", "install", "--file", str(hooks_file))
    assert code == 0, err
    assert read(hooks_file) == {event: [hook(capture(mem))] for event in EVENTS}
    assert list(read(hooks_file)) == EVENTS
    assert hooks_file.stat().st_mode & 0o777 == 0o600
    assert f"{len(EVENTS)} hooks" in out
    assert capture(mem) in out
    # A hook runs with Droid's environment, so the command names everything itself.
    assert THIS_MEM.is_absolute()
    assert mem.home.is_absolute()
    assert "mem init" in err

    initialized = Mem(home=down_cfg.home, port=down_cfg.port, capsys=mem.capsys)
    assert initialized("hooks", "install", "--file", str(hooks_file))[2] == ""

    # The command carries the home and the port. The host has no option to carry it.
    with monkeypatch.context() as mp:
        mp.setenv("AGENT_MEMORY_HOST", "127.0.0.1")
        code, _, err = mem("hooks", "install", "--file", str(hooks_file))
        assert code == 0
        assert "AGENT_MEMORY_HOST" in err


def test_install_preserves_other_hooks_idempotence_and_symlinks(mem, hooks_file, tmp_path):
    hooks_file.write_text(json.dumps(theirs()))
    hooks_file.chmod(0o640)
    code, out, _ = mem("hooks", "install", "--file", str(hooks_file))
    assert code == 0
    found = read(hooks_file)
    assert list(found)[:3] == list(theirs())
    assert found["PreToolUse"] == theirs()["PreToolUse"]
    assert found["SessionStart"] == [*theirs()["SessionStart"], hook(capture(mem))]
    assert found["UserPromptSubmit"] == [hook(capture(mem))]
    assert "2 other hooks" in out
    assert hooks_file.stat().st_mode & 0o777 == 0o640

    first, written = hooks_file.read_bytes(), hooks_file.stat().st_ino
    assert mem("hooks", "install", "--file", str(hooks_file))[0] == 0
    # Not written again either: Droid tells its user when the file changes under it.
    assert (hooks_file.read_bytes(), hooks_file.stat().st_ino) == (first, written)
    # For another port, and with a flag: one command at each hook event still, the new one.
    moved = Mem(home=mem.home, port=mem.port + 1, capsys=mem.capsys)
    assert moved("hooks", "install", "--keep-raw", "--file", str(hooks_file))[0] == 0
    found = read(hooks_file)
    assert list(found) == list(json.loads(first))
    assert found["Stop"] == [hook(capture(moved, "--keep-raw"))]
    assert found["SessionStart"] == [
        *theirs()["SessionStart"],
        hook(capture(moved, "--keep-raw")),
    ]

    # A hooks file kept elsewhere and linked into place stays a link.
    kept = tmp_path / "dotfiles" / "hooks.json"
    kept.parent.mkdir()
    kept.write_text(json.dumps(theirs()))
    linked_dir = tmp_path / "linked-factory"
    linked_dir.mkdir()
    linked_hooks = linked_dir / "hooks.json"
    linked_hooks.symlink_to(kept)
    assert mem("hooks", "install", "--file", str(linked_hooks))[0] == 0
    assert linked_hooks.is_symlink()
    assert read(kept)["Stop"] == [hook(capture(mem))]


def test_install_prunes_unneeded_events_and_toggles_pre_tool(mem, hooks_file, tmp_path):
    # Written by hand at hook events where it records nothing, or twice where it does.
    by_hand = "mem event --harness droid"
    audit = {"type": "command", "command": "/usr/local/bin/audit.sh"}
    hooks_file.write_text(
        json.dumps(
            {
                "PostToolUse": [hook(by_hand)],
                "PreToolUse": [{"matcher": "Execute", "hooks": [audit, hook(by_hand)["hooks"][0]]}],
                "Notification": [hook(by_hand), hook(by_hand)],
            }
        )
    )
    code, out, _ = mem("hooks", "status", "--file", str(hooks_file))
    assert code == 1
    lines = {line.split()[0]: line for line in out.splitlines() if line.startswith("  ")}
    assert "repeated 2 times" in lines["Notification"]
    assert "not needed" in lines["PostToolUse"]
    code, out, _ = mem("hooks", "install", "--file", str(hooks_file))
    assert code == 0
    assert "PostToolUse, PreToolUse" in out
    found = read(hooks_file)
    assert "PostToolUse" not in found
    assert found["PreToolUse"] == [{"matcher": "Execute", "hooks": [audit]}]
    assert found["Notification"] == [hook(capture(mem))]

    pre_tool_dir = tmp_path / "pre-tool-factory"
    pre_tool_dir.mkdir()
    pre_tool_hooks = pre_tool_dir / "hooks.json"
    assert mem("hooks", "install", "--record-pre-tool", "--file", str(pre_tool_hooks))[0] == 0
    found = read(pre_tool_hooks)
    assert list(found) == [*EVENTS, "PreToolUse"]
    assert found["PreToolUse"] == [hook(capture(mem, "--record-pre-tool"))]
    code, out, _ = mem("hooks", "status", "--file", str(pre_tool_hooks))
    assert code == 0
    assert "not needed" not in out
    # Installed again without the flag, nothing runs before a tool call.
    assert mem("hooks", "install", "--file", str(pre_tool_hooks))[0] == 0
    assert list(read(pre_tool_hooks)) == EVENTS


def test_install_and_uninstall_preserve_compound_and_unrecognised_entries(
    mem, hooks_file, tmp_path
):
    # Taking one of these out would take the rest of its command with it.
    longer = [
        "mem event --harness droid || true",
        "cd /somewhere && uv run mem event --harness droid",
        "mem event --harness droid 2>/dev/null",
        "/usr/local/bin/notify.sh; mem event --harness droid",
    ]
    written = {"Notification": [hook(command) for command in longer]}
    hooks_file.write_text(json.dumps(written))
    code, out, err = mem("hooks", "install", "--file", str(hooks_file))
    assert code == 0
    assert read(hooks_file)["Notification"] == [*written["Notification"], hook(capture(mem))]
    assert "4 other hooks" in out
    # It says so, because capture now runs more than once at that hook event.
    for command in longer:
        assert command in err
    code, out, _ = mem("hooks", "status", "--file", str(hooks_file))
    assert code == 0
    for command in longer:
        assert command in out
    assert mem("hooks", "uninstall", "--file", str(hooks_file))[0] == 0
    assert read(hooks_file) == written

    odd_dir = tmp_path / "odd-factory"
    odd_dir.mkdir()
    odd_hooks = odd_dir / "hooks.json"
    odd = [
        "a string",
        {"hooks": "not a list"},
        {"matcher": "Execute"},
        {"hooks": [7, {}]},
        # Another command with an `event` of its own, and mem doing something else.
        hook("/usr/local/bin/tracker event --harness droid"),
        hook("mem ingest --spool"),
        hook("mem --home event spool status"),
        hook("mem event --harness droid 'unfinished"),
    ]
    odd_hooks.write_text(json.dumps({"Stop": odd, "Later": []}))
    assert mem("hooks", "install", "--file", str(odd_hooks))[0] == 0
    assert read(odd_hooks)["Stop"] == [*odd, hook(capture(mem))]
    assert read(odd_hooks)["Later"] == []
    assert mem("hooks", "uninstall", "--file", str(odd_hooks))[0] == 0
    assert read(odd_hooks) == {"Stop": odd, "Later": []}


def test_uninstall_removes_mem_hooks_and_leaves_file_clean(mem, hooks_file, tmp_path):
    hooks_file.write_text(json.dumps(theirs()))
    assert mem("hooks", "install", "--file", str(hooks_file))[0] == 0
    code, out, _ = mem("hooks", "uninstall", "--file", str(hooks_file))
    assert code == 0
    # An event that held nothing before mem's hook holds nothing after, and is not kept.
    assert read(hooks_file) == {event: groups for event, groups in theirs().items() if groups}
    assert list(read(hooks_file)) == ["SessionStart", "PreToolUse"]
    assert f"{len(EVENTS)} hooks" in out
    assert "2 other hooks" in out
    # With nothing of mem's in it the file is not written again.
    hooks_file.write_text(json.dumps(theirs()))
    before = hooks_file.read_bytes()
    code, out, _ = mem("hooks", "uninstall", "--file", str(hooks_file))
    assert (code, hooks_file.read_bytes()) == (0, before)
    assert "no hook" in out
    hooks_file.unlink()
    assert mem("hooks", "uninstall", "--file", str(hooks_file))[0] == 0
    assert not hooks_file.exists()

    ctx_dir = tmp_path / "ctx-uninstall-factory"
    ctx_dir.mkdir()
    ctx_hooks = ctx_dir / "hooks.json"
    longer_ctx = "mem context --from-hook || true"
    ctx_hooks.write_text(
        json.dumps({"SessionStart": [*theirs()["SessionStart"], hook(longer_ctx)]})
    )
    assert mem("hooks", "install", "--session-start-context", "--file", str(ctx_hooks))[0] == 0
    assert len(read(ctx_hooks)["SessionStart"]) == 4

    code, out, err = mem("hooks", "uninstall", "--file", str(ctx_hooks))
    assert code == 0
    assert f"{len(EVENTS) + 1} hooks" in out
    assert longer_ctx in err
    assert read(ctx_hooks) == {"SessionStart": [*theirs()["SessionStart"], hook(longer_ctx)]}


def test_status_says_at_which_hook_events_capture_runs(mem, hooks_file):
    code, out, _ = mem("hooks", "status", "--file", str(hooks_file))
    assert code == 1
    assert out.count("missing") == len(EVENTS)
    assert mem("hooks", "install", "--keep-raw", "--file", str(hooks_file))[0] == 0
    code, out, _ = mem("hooks", "status", "--file", str(hooks_file))
    assert code == 0
    assert out.count("installed") >= len(EVENTS)
    assert "missing" not in out
    # Read with another port in use, the same file runs something else.
    moved = Mem(home=mem.home, port=mem.port + 1, capsys=mem.capsys)
    code, out, _ = moved("hooks", "status", "--file", str(hooks_file))
    assert code == 1
    assert out.count("differs") == len(EVENTS)
    assert capture(mem, "--keep-raw") in out
    # One hook event short, and one too many.
    found = read(hooks_file)
    del found["Stop"]
    found["PostToolUse"] = [hook(capture(mem))]
    hooks_file.write_text(json.dumps(found))
    code, out, _ = mem("hooks", "status", "--file", str(hooks_file))
    assert code == 1
    lines = {line.split()[0]: line for line in out.splitlines() if line.startswith("  ")}
    assert "missing" in lines["Stop"]
    assert "not needed" in lines["PostToolUse"]
    assert "installed" in lines["SessionEnd"]


@pytest.mark.parametrize(
    "content",
    ["not json", "[]", '{"Stop": {"hooks": []}}'],
    ids=["not JSON", "not an object", "an event that is not a list"],
)
def test_install_leaves_a_file_it_cannot_understand_alone(mem, hooks_file, content):
    hooks_file.write_text(content)
    code, _, err = mem("hooks", "install", "--file", str(hooks_file))
    assert code == 1
    assert str(hooks_file) in err
    assert "nothing was changed" in err
    assert hooks_file.read_text() == content


def test_install_refuses_hidden_unreadable_legacy_or_missing_dir(mem, hooks_file, tmp_path):
    # Droid runs a hook event from settings.json only when hooks.json does not define it.
    settings = hooks_file.with_name("settings.json")
    settings.write_text(json.dumps({"hooks": theirs()}))
    settings_before = settings.read_bytes()
    code, _, err = mem("hooks", "install", "--file", str(hooks_file))
    assert code == 1
    assert "settings.json" in err
    assert "SessionStart" in err
    assert "PreToolUse" not in err
    assert "UserPromptSubmit" not in err
    assert "/usr/local/bin/probe.py" not in err
    assert "/usr/local/bin/audit.sh" not in err
    assert not hooks_file.exists()
    assert settings.read_bytes() == settings_before
    settings.write_text(json.dumps({"model": "some-model"}))
    assert mem("hooks", "install", "--file", str(hooks_file))[0] == 0
    nowhere = hooks_file.parent / "absent" / "hooks.json"
    code, _, err = mem("hooks", "install", "--file", str(nowhere))
    assert code == 1
    assert "does not exist" in err

    # Settings with a comment are not JSON: a mention of hooks is taken for some.
    unreadable_dir = tmp_path / "unreadable-factory"
    unreadable_dir.mkdir()
    unreadable_hooks = unreadable_dir / "hooks.json"
    unreadable_settings = unreadable_hooks.with_name("settings.json")
    unreadable_settings.write_text('{\n  // my hooks\n  "hooks": {"Stop": []}\n}\n')
    code, _, err = mem("hooks", "install", "--file", str(unreadable_hooks))
    assert (code, unreadable_hooks.exists()) == (1, False)
    assert "settings.json" in err
    unreadable_settings.unlink()
    # The file Droid kept its hooks in before still loads while there is no hooks.json.
    before = unreadable_hooks.parent / "hooks" / "hooks.json"
    before.parent.mkdir()
    before.write_text(json.dumps(theirs()))
    code, _, err = mem("hooks", "install", "--file", str(unreadable_hooks))
    assert (code, unreadable_hooks.exists()) == (1, False)
    assert str(before) in err


def test_install_settings_overlap_allows_disjoint_and_refuses_newly_hidden(
    mem, hooks_file, tmp_path
):
    settings = hooks_file.with_name("settings.json")
    secret_cmd = "/usr/local/bin/other-tool --secret-flag"
    settings.write_text(
        json.dumps(
            {
                "hooks": {
                    "PostToolUse": [hook(secret_cmd)],
                    "PreToolUse": [hook("/usr/local/bin/pre-tool.sh")],
                    "Stop": [],
                }
            }
        )
    )
    settings_before = settings.read_bytes()

    code, out, err = mem("hooks", "install", "--file", str(hooks_file))
    assert code == 0, err
    assert "settings.json" not in out
    assert "settings.json" not in err
    assert secret_cmd not in out
    assert secret_cmd not in err
    assert settings.read_bytes() == settings_before

    code, out, _ = mem("hooks", "status", "--file", str(hooks_file))
    assert code == 0
    assert "hides" not in out
    assert secret_cmd not in out
    assert settings.read_bytes() == settings_before

    # Asking for --record-pre-tool would now hide settings.json's PreToolUse hook.
    hooks_before = hooks_file.read_bytes()
    code, _, err = mem("hooks", "install", "--record-pre-tool", "--file", str(hooks_file))
    assert code == 1
    assert "settings.json" in err
    assert "PreToolUse" in err
    assert "PostToolUse" not in err
    assert "/usr/local/bin/pre-tool.sh" not in err
    assert hooks_file.read_bytes() == hooks_before
    assert settings.read_bytes() == settings_before

    # hooks.json already exists with PostToolUse only, so Stop and SessionStart in settings.json
    # still run now. Installing capture would define them and switch them off.
    overlap_dir = tmp_path / "overlap-factory"
    overlap_dir.mkdir()
    overlap_hooks = overlap_dir / "hooks.json"
    overlap_hooks.write_text(json.dumps({"PostToolUse": [hook("/usr/local/bin/in-hooks.sh")]}))
    overlap_hooks_before = overlap_hooks.read_bytes()
    overlap_settings = overlap_hooks.with_name("settings.json")
    overlap_settings.write_text(
        json.dumps(
            {
                "hooks": {
                    "PostToolUse": [hook("/usr/local/bin/already-hidden.sh")],
                    "SessionStart": [hook("/usr/local/bin/other-start.sh")],
                    "Stop": [hook("/usr/local/bin/other-stop.sh")],
                    "SubagentStop": [hook("/usr/local/bin/other-subagent.sh")],
                }
            }
        )
    )
    overlap_settings_before = overlap_settings.read_bytes()

    code, _, err = mem("hooks", "install", "--file", str(overlap_hooks))
    assert code == 1
    assert "settings.json" in err
    assert "SessionStart" in err
    assert "Stop" in err
    assert "PostToolUse" not in err
    assert "SubagentStop" not in err
    for cmd in ("already-hidden.sh", "other-start.sh", "other-stop.sh", "other-subagent.sh"):
        assert cmd not in err
    assert overlap_hooks.read_bytes() == overlap_hooks_before
    assert overlap_settings.read_bytes() == overlap_settings_before


def test_already_hidden_settings_hooks_warn_on_install_and_show_in_status(
    mem, hooks_file, tmp_path
):
    # hooks.json already defines capture's events; another tool later wrote settings.json.
    assert mem("hooks", "install", "--file", str(hooks_file))[0] == 0
    settings = hooks_file.with_name("settings.json")
    settings.write_text(
        json.dumps(
            {
                "hooks": {
                    "SessionStart": [hook("/usr/local/bin/tool-start.sh")],
                    "Stop": [hook("/usr/local/bin/tool-stop.sh")],
                    "PostToolUse": [hook("/usr/local/bin/tool-post.sh")],
                }
            }
        )
    )
    settings_before = settings.read_bytes()

    code, out, err = mem("hooks", "install", "--keep-raw", "--file", str(hooks_file))
    assert code == 0, err
    assert "SessionStart, Stop" in err
    assert "PostToolUse" not in err
    for cmd in ("tool-start.sh", "tool-stop.sh", "tool-post.sh"):
        assert cmd not in out
        assert cmd not in err
    assert settings.read_bytes() == settings_before

    status_dir = tmp_path / "status-hidden-factory"
    status_dir.mkdir()
    status_hooks = status_dir / "hooks.json"
    status_settings = status_hooks.with_name("settings.json")
    settings_payload = {
        "hooks": {
            "SessionStart": [hook("/usr/local/bin/tool-cmd --a")],
            "SessionEnd": [hook("/usr/local/bin/tool-cmd --b")],
            "UserPromptSubmit": [hook("/usr/local/bin/tool-cmd --c")],
            "Notification": [hook("/usr/local/bin/tool-cmd --d")],
            "Stop": [hook("/usr/local/bin/tool-cmd --e")],
            "PostToolUse": [hook("/usr/local/bin/tool-cmd --f")],
            "PreToolUse": [hook("/usr/local/bin/tool-cmd --g")],
            "PreCompact": [],
        }
    }
    status_settings.write_text(json.dumps(settings_payload))
    status_settings_before = status_settings.read_bytes()

    # Without hooks.json, nothing is hidden.
    code, out, _ = mem("hooks", "status", "--file", str(status_hooks))
    assert code == 1
    assert "hides" not in out
    assert "/usr/local/bin/tool-cmd" not in out

    # Write hooks.json holding mem's capture events plus another tool's PreToolUse.
    hooks_data = {event: [hook(capture(mem))] for event in EVENTS}
    hooks_data["PreToolUse"] = [hook("/usr/local/bin/in-hooks-pre.sh")]
    status_hooks.write_text(json.dumps(hooks_data))

    code, out, _ = mem("hooks", "status", "--file", str(status_hooks))
    assert code == 0
    hidden_lines = [line for line in out.splitlines() if "hides hooks" in line]
    assert len(hidden_lines) == 1
    hidden_line = hidden_lines[0]
    for event in ("SessionStart", "SessionEnd", "UserPromptSubmit", "Notification", "Stop"):
        assert event in hidden_line
    assert "PreToolUse" in hidden_line
    assert "PostToolUse" not in hidden_line
    assert "PreCompact" not in hidden_line
    assert "/usr/local/bin/tool-cmd" not in out
    assert status_settings.read_bytes() == status_settings_before

    # Non-JSON settings.json that mentions hooks is reported without failing status.
    status_settings.write_text('{\n  // comment\n  "hooks": {"Stop": []}\n}\n')
    code, out, _ = mem("hooks", "status", "--file", str(status_hooks))
    assert code == 0
    assert "settings.json" in out
    assert "not JSON" in out


def test_install_names_the_mem_it_is_told_to(mem, hooks_file, tmp_path):
    code, _, err = mem("hooks", "install", "--file", str(hooks_file), "--mem", "/no/such/mem")
    assert code == 1
    assert "/no/such/mem" in err
    assert not hooks_file.exists()
    other = tmp_path / "bin" / "mem"
    other.parent.mkdir()
    other.write_text("#!/bin/sh\n")
    other.chmod(0o755)
    assert mem("hooks", "install", "--file", str(hooks_file), "--mem", str(other))[0] == 0
    assert shlex.split(read(hooks_file)["Stop"][0]["hooks"][0]["command"])[0] == str(other)
    assert mem("hooks", "status", "--file", str(hooks_file), "--mem", str(other))[0] == 0
    assert mem("hooks", "status", "--file", str(hooks_file))[0] == 1
    # Under another name its hooks would not be found again, to change or to take out.
    renamed = other.with_name("agent-mem")
    other.rename(renamed)
    before = hooks_file.read_bytes()
    code, _, err = mem("hooks", "install", "--file", str(hooks_file), "--mem", str(renamed))
    assert code == 1
    assert "not named mem" in err
    assert hooks_file.read_bytes() == before


def test_the_installed_command_runs_as_a_hook(down_cfg, hooks_file, capsys, monkeypatch):
    for var in ("AGENT_MEMORY_HOME", "AGENT_MEMORY_HOST", "AGENT_MEMORY_PORT"):
        monkeypatch.delenv(var, raising=False)
    mem = Mem(home=down_cfg.home, port=down_cfg.port, capsys=capsys)
    assert mem("hooks", "install", "--file", str(hooks_file))[0] == 0
    command = read(hooks_file)["Notification"][0]["hooks"][0]["command"]
    payload = {
        "session_id": "installed-hook",
        "cwd": "/synthetic/hooks",
        "hook_event_name": "Notification",
        "message": "Droid needs your input",
    }
    # As Droid runs it: through a shell, the payload on stdin, somewhere else.
    ran = subprocess.run(
        command,
        shell=True,
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        timeout=60,
        cwd="/",
        check=False,
    )
    assert (ran.returncode, ran.stdout) == (0, "")
    assert Spool(down_cfg.spool_dir).status()[0].lines == 1


def test_session_start_context_is_opt_in_and_converges_cleanly(mem, hooks_file):
    # Without --session-start-context, install only writes capture hooks; status says off (exit 0).
    hooks_file.write_text(json.dumps(theirs()))
    assert mem("hooks", "install", "--file", str(hooks_file))[0] == 0
    code, out, _ = mem("hooks", "status", "--file", str(hooks_file))
    assert code == 0
    lines = {line.split()[0]: line for line in out.splitlines() if line.startswith("  ")}
    assert "off" in lines["SessionStart(context)"]

    # Budget flags without --session-start-context are rejected without changing the file.
    before = hooks_file.read_bytes()
    code, _, err = mem("hooks", "install", "--context-max-chars", "1200", "--file", str(hooks_file))
    assert code == 1
    assert "--session-start-context" in err
    assert hooks_file.read_bytes() == before

    # Opting in adds a second SessionStart command beside capture and preserves existing hooks.
    code, out, _ = mem("hooks", "install", "--session-start-context", "--file", str(hooks_file))
    assert code == 0
    found = read(hooks_file)
    assert found["SessionStart"] == [
        *theirs()["SessionStart"],
        hook(capture(mem)),
        hook(context_cmd(mem)),
    ]
    assert found["Stop"] == [hook(capture(mem))]
    assert context_cmd(mem) in out

    # Status reports SessionStart(context) installed and exits 0; re-installing is idempotent.
    code, out, _ = mem("hooks", "status", "--file", str(hooks_file))
    assert code == 0
    lines = {line.split()[0]: line for line in out.splitlines() if line.startswith("  ")}
    assert "installed" in lines["SessionStart(context)"]
    first, ino = hooks_file.read_bytes(), hooks_file.stat().st_ino
    assert mem("hooks", "install", "--session-start-context", "--file", str(hooks_file))[0] == 0
    assert (hooks_file.read_bytes(), hooks_file.stat().st_ino) == (first, ino)

    # Custom budgets are emitted as trailing flags and pass status.
    code, _, _ = mem(
        "hooks",
        "install",
        "--session-start-context",
        "--context-max-chars",
        "1200",
        "--context-max-items",
        "5",
        "--file",
        str(hooks_file),
    )
    assert code == 0
    assert read(hooks_file)["SessionStart"][-1] == hook(
        context_cmd(mem, "--max-chars", "1200", "--max-items", "5")
    )
    assert mem("hooks", "status", "--file", str(hooks_file))[0] == 0

    # Re-running install WITHOUT --session-start-context removes the context hook, keeps capture.
    code, out, _ = mem("hooks", "install", "--file", str(hooks_file))
    assert code == 0
    assert "took mem context out" in out
    assert read(hooks_file)["SessionStart"] == [*theirs()["SessionStart"], hook(capture(mem))]
    assert mem("hooks", "status", "--file", str(hooks_file))[0] == 0


def test_status_validates_context_hook_bounds_and_misconfiguration(mem, hooks_file):
    from agent_memory.mcp_server import ranking

    assert mem("hooks", "install", "--session-start-context", "--file", str(hooks_file))[0] == 0

    # Wrong port/home -> differs, exits 1.
    moved = Mem(home=mem.home, port=mem.port + 1, capsys=mem.capsys)
    code, out, _ = moved("hooks", "status", "--file", str(hooks_file))
    assert code == 1
    lines = {line.split()[0]: line for line in out.splitlines() if line.startswith("  ")}
    assert "differs" in lines["SessionStart(context)"]

    # Missing --from-hook or unexpected trailing flag -> differs, exits 1.
    bad_flags = read(hooks_file)
    bad_flags["SessionStart"][-1] = hook(context_cmd(mem) + " --bogus")
    hooks_file.write_text(json.dumps(bad_flags))
    code, out, _ = mem("hooks", "status", "--file", str(hooks_file))
    assert code == 1
    lines = {line.split()[0]: line for line in out.splitlines() if line.startswith("  ")}
    assert "differs" in lines["SessionStart(context)"]

    # Repeated at SessionStart -> repeated 2 times, exits 1.
    repeated = read(hooks_file)
    repeated["SessionStart"] = [
        hook(capture(mem)),
        hook(context_cmd(mem)),
        hook(context_cmd(mem)),
    ]
    hooks_file.write_text(json.dumps(repeated))
    code, out, _ = mem("hooks", "status", "--file", str(hooks_file))
    assert code == 1
    lines = {line.split()[0]: line for line in out.splitlines() if line.startswith("  ")}
    assert "repeated 2 times" in lines["SessionStart(context)"]

    # Placed on a non-SessionStart event -> not needed, exits 1; install cleans it up.
    misplaced = {event: [hook(capture(mem))] for event in EVENTS}
    misplaced["Stop"].append(hook(context_cmd(mem)))
    hooks_file.write_text(json.dumps(misplaced))
    code, out, _ = mem("hooks", "status", "--file", str(hooks_file))
    assert code == 1
    lines = {line.split()[0]: line for line in out.splitlines() if line.startswith("  ")}
    assert "not needed" in lines["Stop(context)"]
    assert mem("hooks", "install", "--session-start-context", "--file", str(hooks_file))[0] == 0
    assert mem("hooks", "status", "--file", str(hooks_file))[0] == 0

    # Valid trailing bounds at the documented min/max limits pass status.
    configured = {event: [hook(capture(mem))] for event in EVENTS}
    configured["SessionStart"].append(
        hook(
            context_cmd(
                mem,
                "--max-chars",
                str(ranking.SESSION_START_MIN_CHARS),
                "--max-items",
                str(ranking.SESSION_START_MAX_ITEMS),
            )
        )
    )
    hooks_file.write_text(json.dumps(configured))

    code, out, _ = mem("hooks", "status", "--file", str(hooks_file))
    assert code == 0
    lines = {line.split()[0]: line for line in out.splitlines() if line.startswith("  ")}
    assert "installed" in lines["SessionStart(context)"]


def test_runs_event_context_and_hook_helpers():
    assert runs_event(["--home", "/h", "--port", "9494", "event", "--harness", "droid"])
    assert not runs_event(["--home", "event", "status"])
    assert runs_context(["--home", "/h", "context", "--from-hook", "--bogus"])
    assert runs_context(["--home", "/h", "context", "--from-hook", "--bogus"], from_hook=True)
    assert not runs_context(["--home", "/h", "context", "--bogus"], from_hook=True)
    assert runs_hook(["--home", "/h", "context", "--from-hook", "--bogus"])
    assert runs_hook(["event", "--bogus"])
    assert not runs_hook(["context", "--bogus"])
    assert not runs_hook(["--home", "context", "status"])


@pytest.mark.parametrize(
    "flags",
    [
        ("--max-chars", "notanint"),
        ("--max-items", "abc"),
        ("--max-chars", "1"),
        ("--max-chars", "999999"),
        ("--max-items", "0"),
        ("--max-items", "999"),
        ("--max-items", "4", "--max-items", "4"),
        ("--max-chars",),
        ("--unknown-flag", "1"),
    ],
)
def test_status_rejects_invalid_context_trailing_bounds_and_flags(mem, hooks_file, flags):
    configured = {event: [hook(capture(mem))] for event in EVENTS}
    configured["SessionStart"].append(hook(context_cmd(mem, *flags)))
    hooks_file.write_text(json.dumps(configured))

    code, out, _ = mem("hooks", "status", "--file", str(hooks_file))
    assert code == 1
    lines = {line.split()[0]: line for line in out.splitlines() if line.startswith("  ")}
    assert "differs" in lines["SessionStart(context)"]
