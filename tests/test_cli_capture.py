"""mem event, mem ingest, mem spool status, and the server's startup drain."""

from __future__ import annotations

import io
import json
import os
import threading
import time
from pathlib import Path

import duckdb
import pytest

from agent_memory.adapters.droid import DroidAdapter
from agent_memory.capture import ids
from agent_memory.capture.record import Record, now
from agent_memory.capture.spool import DONE_KEEP_DAYS, Spool
from agent_memory.cli import deliver_hook_event, main, run_server
from agent_memory.db import MEMORY_LIMIT, MemoryClient, MemoryServer, open_direct, sql_literal
from tests.conftest import FIXTURES
from tests.support import run_serve_until_sigterm
from tests.test_cli import Mem


@pytest.fixture
def live_mem(live_cfg, capsys, monkeypatch) -> Mem:
    for var in ("AGENT_MEMORY_HOME", "AGENT_MEMORY_HOST", "AGENT_MEMORY_PORT"):
        monkeypatch.delenv(var, raising=False)
    return Mem(home=live_cfg.home, port=live_cfg.port, capsys=capsys)


@pytest.fixture
def down_mem(down_cfg, capsys, monkeypatch) -> Mem:
    for var in ("AGENT_MEMORY_HOME", "AGENT_MEMORY_HOST", "AGENT_MEMORY_PORT"):
        monkeypatch.delenv(var, raising=False)
    return Mem(home=down_cfg.home, port=down_cfg.port, capsys=capsys)


def feed(monkeypatch, payload) -> None:
    monkeypatch.setattr(
        "sys.stdin", io.StringIO(json.dumps(payload) if not isinstance(payload, str) else payload)
    )


HOOK = {
    "session_id": "cli-1",
    "cwd": "/Users/tester/code/demo",
    "hook_event_name": "UserPromptSubmit",
    "prompt": "hello",
    "message_id": "m1",
}


def kept_raw(client: MemoryClient, harness_session_id: str) -> list[object]:
    """The hook payload stored with each event of a Droid session, None where there is none."""
    sid = ids.session_id("factory-droid", harness_session_id)
    rows = client.query(
        f"SELECT payload::JSON::VARCHAR FROM events WHERE session_id = {sql_literal(sid)} "
        "ORDER BY seq"
    )[1]
    return [(json.loads(row[0]) if row[0] else {}).get("raw") for row in rows]


def test_event_live_delivery_idempotency_noop_compaction_and_keep_raw(
    live_mem, live_cfg, live_client, monkeypatch
):
    with monkeypatch.context() as mp:
        for _ in range(2):
            feed(mp, HOOK)
            # A harness adds a hook's stdout to the agent's context.
            assert live_mem("event", "--harness", "droid") == (0, "", "")
        sid = ids.session_id("factory-droid", "cli-1")
        got = live_client.query(
            f"SELECT content FROM events WHERE session_id = {sql_literal(sid)}"
        )[1]
        assert got == [("hello",)]

        feed(mp, {**HOOK, "hook_event_name": "Stop"})
        assert live_mem("event", "--harness", "droid") == (0, "", "")

        compact_hook = {
            "session_id": "cli-compact",
            "hook_event_name": "PreCompact",
            "message_id": "c1",
            "custom_instructions": {"keep": "decisions"},
        }
        feed(mp, compact_hook)
        assert live_mem("event", "--harness", "droid") == (0, "", "")
        compact_sid = ids.session_id("factory-droid", "cli-compact")
        assert live_client.query(
            f"SELECT kind, content FROM events WHERE session_id = {sql_literal(compact_sid)}"
        )[1] == [("note", '{"keep": "decisions"}')]
        assert not (
            Spool(live_cfg.spool_dir).failed_dir / "factory-droid" / "cli-compact.jsonl"
        ).exists()

        token = live_cfg.read_token()
        for hsid, flags in (("cli-raw", ["--keep-raw"]), ("cli-no-raw", [])):
            feed(mp, {**HOOK, "session_id": hsid, "prompt": f"hello {token}"})
            assert live_mem("event", "--harness", "droid", *flags) == (0, "", "")
        assert kept_raw(live_client, "cli-raw") == [
            {**HOOK, "session_id": "cli-raw", "prompt": "hello [REDACTED:mem_token]"}
        ]
        assert kept_raw(live_client, "cli-no-raw") == [None]


def test_offline_spooling_status_and_write_failure(down_mem, down_cfg, tmp_path, monkeypatch):
    code, out, err = down_mem("spool", "status")
    assert (code, out, err) == (0, "spool is empty\n", "")

    with monkeypatch.context() as mp:
        feed(mp, HOOK)
        code, out, err = down_mem("event", "--harness", "droid")
        assert (code, out) == (0, "")
        assert "spooled to" in err
    spool = Spool(down_cfg.spool_dir)
    assert spool.status()[0].lines == 1
    code, out, _ = down_mem("spool", "status")
    assert code == 0
    assert "factory-droid" in out

    path = write_transcript(tmp_path / "down-import.jsonl", turn(1))
    for _ in range(2):
        code, out, _ = down_mem("ingest", "--harness", "droid", "--transcript", str(path))
        assert code == 0
        assert "spooled to" in out
    assert spool.path_for("factory-droid", "down-import").read_text().count("\n") == 4
    assert spool.status()[0].lines == 5

    def full_disk(spool, records):
        raise OSError("synthetic full disk")

    with monkeypatch.context() as mp:
        mp.setattr(Spool, "append", full_disk)
        feed(mp, HOOK)
        code, out, err = down_mem("event", "--harness", "droid")
        assert (code, out) == (1, "")
        assert "nothing could be kept" in err


def test_event_never_exits_2_on_bad_input(live_mem, monkeypatch):
    # A harness reads exit 2 from a hook as "block the agent".
    feed(monkeypatch, "not json")
    code, out, err = live_mem("event", "--harness", "droid")
    assert (code, out) == (1, "")
    assert "not JSON" in err
    feed(monkeypatch, ["not", "an", "object"])
    code, out, err = live_mem("event", "--harness", "droid")
    assert (code, out) == (1, "")
    assert "JSON object" in err
    feed(monkeypatch, {"hook_event_name": "Stop"})
    code, out, err = live_mem("event", "--harness", "droid")
    assert (code, out) == (1, "")
    assert "session_id" in err
    feed(monkeypatch, HOOK)
    code, out, err = live_mem("event", "--harness", "vibe")
    assert (code, out) == (1, "")
    assert "no adapter" in err
    feed(monkeypatch, HOOK)
    code, out, err = live_mem("event")
    assert (code, out) == (1, "")
    assert "--harness" in err
    feed(monkeypatch, HOOK)
    assert live_mem("event", "--harness", "droid", "--no-such-option")[0] == 1
    feed(monkeypatch, HOOK)
    assert main(["--port", "not-a-port", "event", "--harness", "droid"]) == 1


# The transcript, read at the hooks where the harness has written what no hook carries


def turn(n: int, *, outcome: bool = True) -> list[dict]:
    """The entries Droid writes for a turn: the prompt, the reply, and then its outcome."""
    entries: list[dict] = [
        {
            "type": "message",
            "id": f"p{n}",
            "timestamp": f"2026-11-11T10:{n:02d}:01Z",
            "message": {"role": "user", "content": [{"type": "text", "text": f"Prompt {n}."}]},
        },
        {
            "type": "message",
            "id": f"r{n}",
            "timestamp": f"2026-11-11T10:{n:02d}:02Z",
            "message": {"role": "assistant", "content": [{"type": "text", "text": f"Reply {n}."}]},
        },
    ]
    if outcome:
        entries.append(
            {
                "type": "agent_turn_outcome",
                "turnId": f"p{n}",
                "reason": "completed",
                "resultKind": "text",
            }
        )
    return entries


def write_transcript(path: Path, *turns: list[dict]) -> Path:
    # Droid gives a session's first entry no timestamp.
    entries: list[dict] = [{"type": "session_start", "id": path.stem, "title": "Synthetic"}]
    for entries_of_turn in turns:
        entries.extend(entries_of_turn)
    path.write_text("".join(json.dumps(entry) + "\n" for entry in entries))
    return path


def droid_hook(path: Path, event: str, **fields) -> dict:
    return {
        "session_id": path.stem,
        "transcript_path": str(path),
        "cwd": "/synthetic/hooks",
        "hook_event_name": event,
        **fields,
    }


def kinds_of(client: MemoryClient, harness_session_id: str) -> dict[str, int]:
    sid = ids.session_id("factory-droid", harness_session_id)
    return dict(
        client.query(
            f"SELECT kind, count(*) FROM events WHERE session_id = {sql_literal(sid)} GROUP BY kind"
        )[1]
    )


def imports_of(client: MemoryClient, harness_session_id: str) -> list[tuple]:
    """Where each import of a session's transcript began and ended."""
    sid = ids.session_id("factory-droid", harness_session_id)
    return client.query(
        "SELECT cursor_start, cursor_end, range_start, range_end FROM capture_observations "
        f"WHERE session_id = {sql_literal(sid)} AND source_mode = 'transcript_import' "
        "ORDER BY range_end"
    )[1]


def test_stop_and_session_end_hooks_advance_transcript_cursor(
    live_mem, live_client, tmp_path, monkeypatch
):
    stop_path = write_transcript(tmp_path / f"{tmp_path.name}-stop.jsonl", turn(1, outcome=False))
    feed(monkeypatch, droid_hook(stop_path, "Stop", message_id="r1"))
    assert live_mem("event", "--harness", "droid") == (0, "", "")
    assert kinds_of(live_client, stop_path.stem) == {
        "session_start": 1,
        "user_msg": 1,
        "assistant_msg": 1,
    }
    # Droid writes a turn's outcome after its Stop hook has run, so it comes with the next.
    write_transcript(stop_path, turn(1), turn(2, outcome=False))
    feed(monkeypatch, droid_hook(stop_path, "Stop", message_id="r2"))
    assert live_mem("event", "--harness", "droid") == (0, "", "")
    assert kinds_of(live_client, stop_path.stem) == {
        "session_start": 1,
        "user_msg": 2,
        "assistant_msg": 2,
        "outcome": 1,
    }
    assert imports_of(live_client, stop_path.stem) == [(None, "r1", 1, 3), ("r1", "r2", 4, 6)]
    # A Stop with nothing added since leaves no trace.
    feed(monkeypatch, droid_hook(stop_path, "Stop", message_id="r2"))
    assert live_mem("event", "--harness", "droid") == (0, "", "")
    assert len(imports_of(live_client, stop_path.stem)) == 2

    end_path = write_transcript(tmp_path / f"{tmp_path.name}-end.jsonl", turn(1, outcome=False))
    feed(monkeypatch, droid_hook(end_path, "Stop", message_id="r1"))
    assert live_mem("event", "--harness", "droid") == (0, "", "")
    write_transcript(end_path, turn(1))
    feed(monkeypatch, droid_hook(end_path, "SessionEnd", message_id="r1", reason="other"))
    assert live_mem("event", "--harness", "droid") == (0, "", "")
    assert kinds_of(live_client, end_path.stem) == {
        "session_start": 1,
        "user_msg": 1,
        "assistant_msg": 1,
        "outcome": 1,
        "session_end": 1,
    }
    # An outcome has no id of its own, so that import ended on the id of its turn, which is
    # the prompt's too. The next reads on from the outcome, not from the prompt.
    assert imports_of(live_client, end_path.stem) == [(None, "r1", 1, 3), ("r1", "p1", 4, 4)]
    feed(monkeypatch, droid_hook(end_path, "SessionEnd", message_id="r1", reason="other"))
    assert live_mem("event", "--harness", "droid") == (0, "", "")
    assert len(imports_of(live_client, end_path.stem)) == 2
    write_transcript(end_path, turn(1), turn(2, outcome=False))
    feed(monkeypatch, droid_hook(end_path, "Stop", message_id="r2"))
    assert live_mem("event", "--harness", "droid") == (0, "", "")
    assert imports_of(live_client, end_path.stem)[-1] == ("p1", "r2", 5, 6)


def test_hook_transcript_edge_cases_mid_session_rewrite_and_unreadable(
    live_mem, live_client, tmp_path, monkeypatch
):
    # Hooks installed while a session is running: the first record the ledger gets of it
    # is a prompt, and the session's row is written with the time of that hook.
    mid_path = write_transcript(tmp_path / f"{tmp_path.name}-mid.jsonl", turn(1))
    feed(monkeypatch, droid_hook(mid_path, "UserPromptSubmit", prompt="Prompt 2.", message_id="p2"))
    assert live_mem("event", "--harness", "droid") == (0, "", "")
    write_transcript(mid_path, turn(1), turn(2, outcome=False))
    feed(monkeypatch, droid_hook(mid_path, "Stop", message_id="r2"))
    assert live_mem("event", "--harness", "droid") == (0, "", "")
    sid = ids.session_id("factory-droid", mid_path.stem)
    session = f"FROM session_summary WHERE session_id = {sql_literal(sid)}"
    # A transcript's first entry is dated a millisecond before the first that has a time.
    began = "TIMESTAMPTZ '2026-11-11 10:01:00.999+00'"
    assert live_client.query(f"SELECT started_at = {began} {session}")[1] == [(True,)]
    assert live_client.query(f"SELECT recorded_started_at > {began} {session}")[1] == [(True,)]

    rewritten_path = write_transcript(
        tmp_path / f"{tmp_path.name}-rewrite.jsonl", turn(1, outcome=False)
    )
    feed(monkeypatch, droid_hook(rewritten_path, "Stop", message_id="r1"))
    assert live_mem("event", "--harness", "droid") == (0, "", "")
    # The file no longer holds, at the line that import ended on, the entry it ended on.
    write_transcript(rewritten_path, turn(2, outcome=False), turn(3, outcome=False))
    feed(monkeypatch, droid_hook(rewritten_path, "Stop", message_id="r3"))
    assert live_mem("event", "--harness", "droid") == (0, "", "")
    assert kinds_of(live_client, rewritten_path.stem) == {
        "session_start": 1,
        "user_msg": 3,
        "assistant_msg": 3,
    }
    assert imports_of(live_client, rewritten_path.stem)[-1] == (None, "r3", 1, 5)

    gone = tmp_path / f"{tmp_path.name}-gone.jsonl"
    feed(monkeypatch, droid_hook(gone, "SessionEnd", message_id="r1", reason="other"))
    code, out, err = live_mem("event", "--harness", "droid")
    assert (code, out) == (1, "")
    assert "transcript" in err
    assert kinds_of(live_client, gone.stem) == {"session_end": 1}
    other = tmp_path / "not-a-transcript.json"
    other.write_text("{}")
    feed(monkeypatch, droid_hook(other, "Stop"))
    code, out, err = live_mem("event", "--harness", "droid")
    assert (code, out) == (1, "")
    assert "transcript" in err


def test_a_stop_hook_reads_on_from_the_import_that_waits_while_the_server_is_down(
    down_mem, down_cfg, tmp_path, monkeypatch
):
    path = write_transcript(tmp_path / "down-turns.jsonl", turn(1))
    spool = Spool(down_cfg.spool_dir)
    feed(monkeypatch, droid_hook(path, "Stop", message_id="r1"))
    code, out, err = down_mem("event", "--harness", "droid")
    assert (code, out) == (0, "")
    assert "spooled to" in err
    assert spool.status()[0].lines == 4
    # With nothing added since, a hook has nothing to keep and nothing to say.
    feed(monkeypatch, droid_hook(path, "Stop", message_id="r1"))
    assert down_mem("event", "--harness", "droid") == (0, "", "")
    assert spool.status()[0].lines == 4
    write_transcript(path, turn(1), turn(2, outcome=False))
    feed(monkeypatch, droid_hook(path, "Stop", message_id="r2"))
    assert down_mem("event", "--harness", "droid")[0] == 0
    # The ledger could not say where the last import ended. The one that waits did, so
    # only the two records of the new turn were read and kept.
    assert spool.status()[0].lines == 6
    server = MemoryServer(down_cfg, export_interval_hours=0)
    server.start()
    try:
        assert down_mem("ingest", "--spool")[0] == 0
        with MemoryClient.from_config(down_cfg) as client:
            assert kinds_of(client, path.stem) == {
                "session_start": 1,
                "user_msg": 2,
                "assistant_msg": 2,
                "outcome": 1,
            }
            assert imports_of(client, path.stem) == [(None, "p1", 1, 4), ("p1", "r2", 5, 6)]
    finally:
        server.stop()


def attributions_of(client: MemoryClient, harness_session_id: str) -> list[tuple[str, object]]:
    """Each event's kind and the `capture_attribution` stored with it, None where there is none."""
    sid = ids.session_id("factory-droid", harness_session_id)
    rows = client.query(
        f"SELECT kind, payload::JSON::VARCHAR FROM events WHERE session_id = {sql_literal(sid)} "
        "ORDER BY ts, kind"
    )[1]
    return [
        (kind, (json.loads(payload) if payload else {}).get("capture_attribution"))
        for kind, payload in rows
    ]


def test_capture_attribution_placement_and_immutability(
    live_mem, live_client, tmp_path, monkeypatch
):
    def message(entry_id: str, second: int, role: str, *parts: dict) -> dict:
        return {
            "type": "message",
            "id": entry_id,
            "timestamp": f"2026-11-11T10:01:{second:02d}Z",
            "message": {"role": role, "content": list(parts)},
        }

    def said(text: str) -> dict:
        return {"type": "text", "text": text}

    finished = [
        message("p1", 1, "user", said("Prompt 1.")),
        message(
            "c1",
            2,
            "assistant",
            said("Looking."),
            {"type": "tool_use", "id": "call-1", "name": "Read", "input": {"file_path": "/x"}},
        ),
        message(
            "t1", 3, "user", {"type": "tool_result", "tool_use_id": "call-1", "content": "found"}
        ),
        message("r1", 4, "assistant", said("Reply 1.")),
        {"type": "agent_turn_outcome", "turnId": "p1", "reason": "completed", "resultKind": "text"},
    ]
    placement_path = write_transcript(
        tmp_path / f"{tmp_path.name}-placement.jsonl", finished, turn(2, outcome=False)
    )
    code, _, err = live_mem("ingest", "--harness", "droid", "--transcript", str(placement_path))
    assert (code, err) == (0, "")

    def in_turn_1(message_id: str, *, has_tool_calls: bool = False) -> dict:
        return {
            "message_id": message_id,
            "turn_id": "p1",
            "turn_complete": True,
            "has_tool_calls": has_tool_calls,
        }

    def in_no_turn_yet(message_id: str) -> dict:
        # An event says nothing of a turn that nothing has named.
        return {"message_id": message_id, "has_tool_calls": False}

    assert attributions_of(live_client, placement_path.stem) == [
        ("session_start", None),
        ("user_msg", in_turn_1("p1")),
        # Every event made from a message says what the message held, the call too.
        ("assistant_msg", in_turn_1("c1", has_tool_calls=True)),
        ("tool_call", in_turn_1("c1", has_tool_calls=True)),
        ("tool_result", in_turn_1("t1")),
        ("assistant_msg", in_turn_1("r1")),
        ("outcome", None),
        # Only an outcome names a turn, and the second turn has none yet.
        ("user_msg", in_no_turn_yet("p2")),
        ("assistant_msg", in_no_turn_yet("r2")),
    ]

    # A turn as Droid's hooks deliver it: the prompt, the reply at Stop, the outcome later.
    immutable_path = write_transcript(
        tmp_path / f"{tmp_path.name}-immutable.jsonl", turn(1, outcome=False)
    )
    feed(
        monkeypatch,
        droid_hook(immutable_path, "UserPromptSubmit", message_id="p1", prompt="Prompt 1."),
    )
    assert live_mem("event", "--harness", "droid") == (0, "", "")
    feed(monkeypatch, droid_hook(immutable_path, "Stop", message_id="r1"))
    assert live_mem("event", "--harness", "droid") == (0, "", "")
    write_transcript(immutable_path, turn(1))
    feed(monkeypatch, droid_hook(immutable_path, "SessionEnd", message_id="r1", reason="other"))
    assert live_mem("event", "--harness", "droid") == (0, "", "")
    got = attributions_of(live_client, immutable_path.stem)
    # The outcome has arrived and named the turn. The reply's event was written before it
    # and no event is rewritten, so it still names no turn, and says nothing of one.
    assert ("outcome", None) in got
    assert [stored for kind, stored in got if kind == "assistant_msg"] == [
        {"message_id": "r1", "has_tool_calls": False}
    ]
    # The hook wrote the prompt before the transcript was read, so its event keeps only
    # what the hook payload carried.
    assert [stored for kind, stored in got if kind == "user_msg"] == [{"message_id": "p1"}]
    assert ("session_end", {"message_id": "r1"}) in got


def test_ingest_waits_for_a_write_that_is_under_way(cfg, tmp_path, capsys, monkeypatch):
    # A hook obeys AGENT_MEMORY_DEADLINE and spools on timeout, whereas transcript ingest uses
    # IMPORT_DEADLINE so importing a session finishes directly against the live ledger.
    for var in ("AGENT_MEMORY_HOME", "AGENT_MEMORY_HOST", "AGENT_MEMORY_PORT"):
        monkeypatch.delenv(var, raising=False)
    mem = Mem(home=cfg.home, port=cfg.port, capsys=capsys)
    server = MemoryServer(cfg, export_interval_hours=0)
    server.start()
    try:
        monkeypatch.setenv("AGENT_MEMORY_DEADLINE", "0.000001")
        feed(monkeypatch, {**HOOK, "session_id": "cli-tight-deadline"})
        code, out, err = mem("event", "--harness", "droid")
        assert (code, out) == (0, "")
        assert "spooled to" in err
        assert Spool(cfg.spool_dir).path_for("factory-droid", "cli-tight-deadline").exists()

        path = write_transcript(tmp_path / f"{tmp_path.name}.jsonl", turn(1))
        code, out, err = mem("ingest", "--harness", "droid", "--transcript", str(path))
        assert code == 0, err
        assert "4 event(s)" in out
        assert "spooled" not in out + err
        assert not Spool(cfg.spool_dir).path_for("factory-droid", path.stem).exists()
        with MemoryClient.from_config(cfg) as client:
            assert kinds_of(client, path.stem) == {
                "session_start": 1,
                "user_msg": 1,
                "assistant_msg": 1,
                "outcome": 1,
            }
    finally:
        server.stop()


@pytest.mark.parametrize("replayed_by", ["serve", "ingest"])
def test_a_kept_hook_payload_survives_the_spool(down_mem, down_cfg, monkeypatch, replayed_by):
    # Neither replay is told what the hook was asked to keep: the spooled record says so.
    token = down_cfg.read_token()
    feed(monkeypatch, {**HOOK, "session_id": "cli-raw", "prompt": f"hello {token}"})
    assert down_mem("event", "--harness", "droid", "--keep-raw")[0] == 0
    feed(monkeypatch, {**HOOK, "session_id": "cli-no-raw"})
    assert down_mem("event", "--harness", "droid")[0] == 0
    redacted = {**HOOK, "session_id": "cli-raw", "prompt": "hello [REDACTED:mem_token]"}
    spooled = [json.loads(f.path.read_text()) for f in Spool(down_cfg.spool_dir).pending()]
    assert {line["harness_session_id"]: line["raw"] for line in spooled} == {
        "cli-raw": redacted,
        "cli-no-raw": None,
    }
    if replayed_by == "serve":
        code, _, err = run_serve_until_sigterm(
            down_cfg,
            args=(
                "--export-interval-hours",
                "0",
                "--transcript-poll-seconds",
                "0",
                "--message-fts-poll-seconds",
                "0",
            ),
            ready=lambda: not Spool(down_cfg.spool_dir).pending(),
        )
        assert code == 0, err
    server = MemoryServer(down_cfg, export_interval_hours=0)
    server.start()
    try:
        if replayed_by == "ingest":
            assert down_mem("ingest", "--spool")[0] == 0
        with MemoryClient.from_config(down_cfg) as client:
            assert kept_raw(client, "cli-raw") == [redacted]
            assert kept_raw(client, "cli-no-raw") == [None]
    finally:
        server.stop()
    assert Spool(down_cfg.spool_dir).pending() == []


def test_event_keeps_a_record_the_ledger_rejects(live_mem, live_cfg, live_client, capsys):
    # No hook payload is meant to produce a record the ledger refuses, so an adapter that
    # returns one stands in for a fault the adapters are not known to have.
    refused = Record(
        agent_id="factory-droid",
        harness_session_id="cli-rejected",
        kind="memory_write",
        ts=now(),
        source_key="bad",
        memory={"content": ""},
    )

    class RefusingAdapter(DroidAdapter):
        def from_hook(self, payload):
            return [refused]

    capsys.readouterr()
    deliver_hook_event(live_cfg, {**HOOK, "session_id": "cli-rejected"}, RefusingAdapter())
    captured = capsys.readouterr()
    out, err = captured.out, captured.err
    assert out == ""
    assert "1 record(s) rejected" in err
    spool = Spool(live_cfg.spool_dir)
    kept = spool.failed_dir / "factory-droid" / "cli-rejected.jsonl"
    assert str(kept) in err
    assert kept.read_text().count("\n") == 1
    sid = ids.session_id("factory-droid", "cli-rejected")
    assert live_client.query(f"SELECT kind FROM events WHERE session_id = {sql_literal(sid)}")[
        1
    ] == [("capture_error",)]
    code, out, _ = live_mem("spool", "status")
    assert code == 0
    assert "rejected" in out
    code, out, _ = live_mem("spool", "retry")
    assert code == 0
    assert "returned 1 rejected record(s)" in out
    assert not kept.exists()
    assert [(s.agent_id, s.lines) for s in spool.status()] == [("factory-droid", 1)]
    assert live_mem("spool", "retry") == (0, "no rejected records\n", "")


def test_ingest_transcript_since_key_and_empty_file(live_mem, live_client, tmp_path):
    transcript = tmp_path / "cli-transcript.jsonl"
    transcript.write_text((FIXTURES / "droid_session.jsonl").read_text())
    code, out, err = live_mem("ingest", "--harness", "droid", "--transcript", str(transcript))
    assert code == 0, err
    assert "1 session(s), 10 event(s)" in out
    code, out, _ = live_mem(
        "ingest",
        "--harness",
        "droid",
        "--transcript",
        str(transcript),
        "--since-key",
        "msg-a2",
        "--include-thinking",
    )
    assert code == 0
    assert "0 event(s)" in out
    sid = ids.session_id("factory-droid", "cli-transcript")
    kinds = live_client.query(
        f"SELECT kind, count(*) FROM events WHERE session_id = {sql_literal(sid)} "
        "GROUP BY kind ORDER BY kind"
    )[1]
    assert dict(kinds) == {
        "assistant_msg": 2,
        "capture_error": 1,
        "compaction": 1,
        "outcome": 1,
        "session_start": 1,
        "tool_call": 1,
        "tool_result": 1,
        "user_msg": 2,
    }
    redacted = live_client.query(
        f"SELECT content FROM events WHERE session_id = {sql_literal(sid)} "
        "AND kind = 'user_msg' ORDER BY seq"
    )[1][0][0]
    assert "[REDACTED:github_token]" in redacted

    empty = tmp_path / "empty-session.jsonl"
    empty.write_text("", encoding="utf-8")
    code, out, err = live_mem("ingest", "--harness", "droid", "--transcript", str(empty))
    assert (code, err) == (0, "")
    assert out == "empty-session.jsonl: nothing new to record\n"


def test_ingest_argument_validation(live_mem, tmp_path):
    code, _, err = live_mem("ingest")
    assert code == 2
    assert "exactly one" in err
    transcript = tmp_path / "t.jsonl"
    transcript.write_text("")
    code, _, err = live_mem("ingest", "--transcript", str(transcript))
    assert code == 2
    assert "--harness" in err
    code, _, err = live_mem("ingest", "--harness", "vibe", "--transcript", str(transcript))
    assert code == 2
    assert "no adapter" in err
    notes = tmp_path / "notes.txt"
    notes.write_text("")
    code, _, err = live_mem("ingest", "--harness", "droid", "--transcript", str(notes))
    assert code == 1
    assert ".jsonl" in err
    code, _, err = live_mem(
        "ingest", "--harness", "droid", "--transcript", str(tmp_path / "missing.jsonl")
    )
    assert code == 2
    code, _, err = live_mem("ingest", "--spool", "--catch-up")
    assert code == 2
    assert "exactly one" in err
    code, _, err = live_mem(
        "ingest", "--catch-up", "--harness", "droid", "--transcript", str(transcript)
    )
    assert code == 2
    assert "exactly one" in err
    # A transcript has no hook payload to keep, and a spooled record says what it kept.
    for args in (("--spool",), ("--harness", "droid", "--transcript", str(transcript))):
        code, _, err = live_mem("ingest", *args, "--keep-raw")
        assert code == 2
        assert "No such option" in err


def replayed_long_ago(mem: Mem, cfg, monkeypatch) -> Path:
    """A file that a replay moved to spool/done/ before the day a replay purges back to."""
    feed(monkeypatch, HOOK)
    assert mem("event", "--harness", "droid")[0] == 0
    spool = Spool(cfg.spool_dir)
    (file,) = spool.pending()
    done = spool.mark_done(file)
    then = time.time() - (DONE_KEEP_DAYS + 1) * 86400
    os.utime(done, (then, then))
    return done


def test_ingest_spool_replay_and_purge_age_thresholds(down_mem, down_cfg, monkeypatch):
    done = replayed_long_ago(down_mem, down_cfg, monkeypatch)
    code, out, _ = down_mem("ingest", "--spool", "--purge-done", "365")
    assert code == 0
    assert "purged" not in out
    assert done.exists()
    code, out, _ = down_mem("ingest", "--spool")
    assert code == 0
    assert "purged 1 replayed file(s)" in out
    assert not done.exists()

    feed(monkeypatch, HOOK)
    assert down_mem("event", "--harness", "droid")[0] == 0
    server = MemoryServer(down_cfg, export_interval_hours=0)
    server.start()
    try:
        code, out, _ = down_mem("ingest", "--spool", "--purge-done", "0")
        assert code == 0
        assert "1 file(s), 2 rows inserted" in out
        assert "purged 1 replayed file(s)" in out
        with MemoryClient.from_config(down_cfg) as client:
            assert client.query("SELECT count(*) FROM events")[1] == [(1,)]
    finally:
        server.stop()
    assert not list(Spool(down_cfg.spool_dir).done_dir.rglob("*.jsonl"))


def test_serve_drains_and_purges_spool_at_startup(down_mem, down_cfg, monkeypatch):
    done = replayed_long_ago(down_mem, down_cfg, monkeypatch)
    feed(monkeypatch, {**HOOK, "session_id": "cli-pending"})
    assert down_mem("event", "--harness", "droid")[0] == 0
    code, out, err = run_serve_until_sigterm(
        down_cfg,
        args=(
            "--export-interval-hours",
            "0",
            "--transcript-poll-seconds",
            "0",
            "--message-fts-poll-seconds",
            "0",
        ),
        ready=lambda: not Spool(down_cfg.spool_dir).pending() and not done.exists(),
    )
    assert code == 0, err
    assert "spool replayed: 1 file(s), 2 rows inserted" in out
    assert "spool purged: 1 replayed file(s) older than 30 days" in out
    assert Spool(down_cfg.spool_dir).pending() == []
    assert not done.exists()


def test_serve_keeps_two_snapshots_unless_told_how_many(down_cfg):
    export_dir = down_cfg.export_dir
    for name in (
        "20200101T000000000000Z",
        "20200102T000000000000Z",
        "20200103T000000000000Z",
    ):
        (export_dir / name).mkdir(parents=True)

    def snapshots() -> list[str]:
        return sorted(p.name for p in export_dir.iterdir() if p.is_dir() and not p.is_symlink())

    code, out, err = run_serve_until_sigterm(
        down_cfg,
        args=("--transcript-poll-seconds", "0", "--message-fts-poll-seconds", "0"),
        ready=lambda: (export_dir / "latest").exists(),
    )
    assert code == 0, err
    assert "exported " in out
    after_default = snapshots()
    assert len(after_default) == 2
    assert after_default[0] == "20200103T000000000000Z"
    assert (export_dir / "latest").resolve().name == after_default[1]

    # Age the newest snapshot past 24h so the next server start exports immediately, and keep 1.
    (export_dir / after_default[1]).rename(export_dir / "20200104T000000000000Z")
    (export_dir / "latest").unlink()
    code, out, err = run_serve_until_sigterm(
        down_cfg,
        args=(
            "--export-keep",
            "1",
            "--transcript-poll-seconds",
            "0",
            "--message-fts-poll-seconds",
            "0",
        ),
        ready=lambda: (export_dir / "latest").exists(),
    )
    assert code == 0, err
    assert "exported " in out
    after_one = snapshots()
    assert len(after_one) == 1
    assert (export_dir / "latest").resolve().name == after_one[0]


def shown(limit: str) -> str:
    """A memory limit as DuckDB reports it once set."""
    con = duckdb.connect()
    try:
        con.execute(f"SET memory_limit = {sql_literal(limit)}")
        return str(con.execute("SELECT current_setting('memory_limit')").fetchall()[0][0])
    finally:
        con.close()


def test_serve_memory_limit_and_step_failure_reporting(down_mem, down_cfg, capsys):
    base_args = (
        "--export-interval-hours",
        "0",
        "--transcript-poll-seconds",
        "0",
        "--message-fts-poll-seconds",
        "0",
    )
    limits: list[object] = []

    def read_limit() -> bool:
        try:
            with MemoryClient.from_config(down_cfg) as client:
                limits.append(client.query("SELECT current_setting('memory_limit')")[1][0][0])
            return True
        except Exception:
            return False

    assert run_serve_until_sigterm(down_cfg, args=base_args, ready=read_limit)[0] == 0
    assert (
        run_serve_until_sigterm(
            down_cfg, args=(*base_args, "--memory-limit", "256MiB"), ready=read_limit
        )[0]
        == 0
    )
    assert limits == [shown(MEMORY_LIMIT), "256.0 MiB"]
    code, out, err = down_mem("serve", "--memory-limit", "lots")
    assert code == 1
    assert "'lots' is not a memory limit" in err
    assert "serving" not in out

    stop = threading.Event()

    class FailingMaintenanceServer(MemoryServer):
        def maintain_corrections(self) -> int:
            stop.set()
            raise RuntimeError("ledger busy")

    capsys.readouterr()
    run_server(
        FailingMaintenanceServer(
            down_cfg,
            export_interval_hours=0,
            transcript_poll_seconds=0,
            message_fts_poll_seconds=0,
        ),
        stop=stop,
        install_signals=False,
        poll_seconds=0.005,
    )
    err = capsys.readouterr().err
    assert "correction maintenance failed: ledger busy" in err
    assert "export failed" not in err


def test_serve_says_what_it_removed_of_an_earlier_servers_temporary_files(down_cfg):
    con = open_direct(down_cfg.db_path)
    try:
        directory = Path(con.execute("SELECT current_setting('temp_directory')").fetchall()[0][0])
    finally:
        con.close()
    directory.mkdir(exist_ok=True)
    left = directory / f"duckdb_temp_{os.getpid() + 1}_0_block-7.block"
    left.write_bytes(b"x" * 2_500_000)
    serve_args = (
        "--export-interval-hours",
        "0",
        "--transcript-poll-seconds",
        "0",
        "--message-fts-poll-seconds",
        "0",
    )
    code, out, err = run_serve_until_sigterm(down_cfg, args=serve_args)
    assert code == 0, err
    assert "temporary files removed: 2.5 MB left by an earlier server" in out
    assert not left.exists()
    code, out, err = run_serve_until_sigterm(down_cfg, args=serve_args)
    assert code == 0, err
    assert "temporary files" not in out


def test_serve_sets_transcript_poll_interval_unless_told_otherwise(
    down_mem, down_cfg, tmp_path, monkeypatch
):
    settled = time.time() - 60.0
    first = write_transcript(tmp_path / "poll-first.jsonl", turn(1))
    os.utime(first, (settled, settled))
    feed(monkeypatch, droid_hook(first, "SessionStart", source="startup"))
    assert down_mem("event", "--harness", "droid")[0] == 0

    def import_count() -> int:
        try:
            with MemoryClient.from_config(down_cfg) as client:
                return int(
                    client.query(
                        "SELECT count(*) FROM capture_observations "
                        "WHERE source_mode = 'transcript_import'"
                    )[1][0][0]
                )
        except Exception:
            return 0

    # With --transcript-poll-seconds 0, serve_forever completes a loop turn (writing an export)
    # without catching up the settled unread transcript.
    code, out, err = run_serve_until_sigterm(
        down_cfg,
        args=("--transcript-poll-seconds", "0", "--message-fts-poll-seconds", "0"),
        ready=lambda: (down_cfg.export_dir / "latest").exists(),
    )
    assert code == 0, err
    assert "exported " in out
    assert "transcript catch-up:" not in out
    con = open_direct(down_cfg.db_path, read_only=True)
    try:
        sid = ids.session_id("factory-droid", first.stem)
        rows = con.execute(
            "SELECT kind, count(*) FROM events WHERE session_id = ? GROUP BY kind", [sid]
        ).fetchall()
    finally:
        con.close()
    assert dict(rows) == {"session_start": 1}

    # With default --transcript-poll-seconds, serve catches up the settled unread transcript.
    code, out, err = run_serve_until_sigterm(
        down_cfg,
        args=("--export-interval-hours", "0", "--message-fts-poll-seconds", "0"),
        ready=lambda: import_count() >= 1,
    )
    assert code == 0, err
    assert "transcript catch-up: 1 session(s)" in out

    # Explicit positive --transcript-poll-seconds catches up a newly spooled session too.
    second = write_transcript(tmp_path / "poll-second.jsonl", turn(1))
    os.utime(second, (settled, settled))
    feed(monkeypatch, droid_hook(second, "SessionStart", source="startup"))
    assert down_mem("event", "--harness", "droid")[0] == 0
    code, out, err = run_serve_until_sigterm(
        down_cfg,
        args=(
            "--transcript-poll-seconds",
            "15",
            "--export-interval-hours",
            "0",
            "--message-fts-poll-seconds",
            "0",
        ),
        ready=lambda: import_count() >= 2,
    )
    assert code == 0, err
    assert "transcript catch-up: 1 session(s)" in out


def test_ingest_catch_up_imports_unread_tail_when_session_end_never_ran(
    live_mem, live_client, tmp_path, monkeypatch
):
    """When Droid exits in a terminal and SessionEnd fails, fallback catch-up imports the
    final turn's outcome and trailing notice without fabricating a session_end event."""
    from datetime import timedelta

    from agent_memory.judge.triggers import fetch_turn_events, segment_turns

    base_ts = now()
    prompt_ts = (base_ts + timedelta(seconds=1)).isoformat()
    reply_ts = (base_ts + timedelta(seconds=2)).isoformat()
    notice_ts = (base_ts + timedelta(seconds=5)).isoformat()
    turn1_no_outcome = [
        {
            "type": "message",
            "id": "p1",
            "timestamp": prompt_ts,
            "message": {"role": "user", "content": [{"type": "text", "text": "Prompt 1."}]},
        },
        {
            "type": "message",
            "id": "r1",
            "timestamp": reply_ts,
            "message": {"role": "assistant", "content": [{"type": "text", "text": "Reply 1."}]},
        },
    ]
    turn1_complete = [
        *turn1_no_outcome,
        {
            "type": "agent_turn_outcome",
            "turnId": "p1",
            "reason": "completed",
            "resultKind": "text",
        },
    ]

    path = write_transcript(tmp_path / "terminal-exit.jsonl", turn1_no_outcome)
    feed(monkeypatch, droid_hook(path, "SessionStart", source="startup"))
    assert live_mem("event", "--harness", "droid") == (0, "", "")
    feed(monkeypatch, droid_hook(path, "UserPromptSubmit", prompt="Prompt 1.", message_id="p1"))
    assert live_mem("event", "--harness", "droid") == (0, "", "")
    feed(monkeypatch, droid_hook(path, "Stop", message_id="r1"))
    assert live_mem("event", "--harness", "droid") == (0, "", "")

    sid = ids.session_id("factory-droid", path.stem)
    turns_before = segment_turns(fetch_turn_events(live_client, session_ids=[sid]))
    assert len(turns_before) == 1
    assert turns_before[0].closed_by == "session_end"

    # Droid writes the turn outcome and the failed-SessionEnd user notice, with no hook.
    notice = {
        "type": "message",
        "id": "n1",
        "timestamp": notice_ts,
        "message": {
            "role": "user",
            "visibility": "user_only",
            "content": [{"type": "text", "text": "SessionEnd hook error: Hook exited with code 1"}],
        },
    }
    write_transcript(path, turn1_complete, [notice])
    os.utime(path, (time.time() + 5, time.time() + 5))

    code, out, err = live_mem("ingest", "--catch-up")
    assert (code, err) == (0, "")
    assert "1 imported, 2 event(s) inserted" in out
    assert kinds_of(live_client, path.stem) == {
        "session_start": 1,
        "user_msg": 1,
        "assistant_msg": 1,
        "outcome": 1,
        "note": 1,
    }
    assert imports_of(live_client, path.stem) == [(None, "r1", 1, 3), ("r1", "n1", 4, 5)]

    turns_after = segment_turns(fetch_turn_events(live_client, session_ids=[sid]))
    assert len(turns_after) == 1
    assert turns_after[0].closed_by == "outcome"
    assert turns_after[0].outcome_reason == "completed"

    # Running catch-up again with no new writes does nothing.
    os.utime(path, (time.time() - 10, time.time() - 10))
    code, out, err = live_mem("ingest", "--catch-up")
    assert (code, err) == (0, "")
    assert "0 imported, 0 event(s) inserted" in out
    assert len(imports_of(live_client, path.stem)) == 2


def test_catch_up_transcripts_initial_import_and_mtime_skew(
    live_mem, live_client, live_cfg, tmp_path, monkeypatch
):
    """Catch-up imports sessions with no prior import and handles coarse filesystem mtime skew
    when the file gained lines past range_end."""
    from agent_memory.capture.pipeline import catch_up_transcripts

    no_stop_path = write_transcript(tmp_path / "no-stop.jsonl", turn(1))
    feed(monkeypatch, droid_hook(no_stop_path, "SessionStart", source="startup"))
    assert live_mem("event", "--harness", "droid") == (0, "", "")
    assert imports_of(live_client, no_stop_path.stem) == []

    initial = catch_up_transcripts(live_cfg)
    assert initial.imported == 1
    assert initial.errors == []
    assert kinds_of(live_client, no_stop_path.stem) == {
        "session_start": 1,
        "user_msg": 1,
        "assistant_msg": 1,
        "outcome": 1,
    }

    coarse_path = write_transcript(tmp_path / "coarse-mtime.jsonl", turn(1, outcome=False))
    feed(monkeypatch, droid_hook(coarse_path, "SessionStart", source="startup"))
    assert live_mem("event", "--harness", "droid") == (0, "", "")
    feed(monkeypatch, droid_hook(coarse_path, "Stop", message_id="r1"))
    assert live_mem("event", "--harness", "droid") == (0, "", "")

    sid = ids.session_id("factory-droid", coarse_path.stem)
    recorded_at = live_client.query(
        "SELECT max(recorded_at) FROM capture_observations "
        f"WHERE session_id = {sql_literal(sid)} AND source_mode = 'transcript_import'"
    )[1][0][0]
    write_transcript(coarse_path, turn(1))
    skewed = recorded_at.timestamp() - 0.5
    os.utime(coarse_path, (skewed, skewed))

    skewed_result = catch_up_transcripts(live_cfg)
    assert skewed_result.imported == 1
    assert kinds_of(live_client, coarse_path.stem)["outcome"] == 1


def test_catch_up_transcripts_settle_guard_and_non_record_tail_watermark(
    live_mem, live_client, live_cfg, tmp_path, monkeypatch
):
    from agent_memory.capture.pipeline import catch_up_transcripts

    path = write_transcript(tmp_path / "watermark.jsonl", turn(1, outcome=False))
    feed(monkeypatch, droid_hook(path, "SessionStart", source="startup"))
    assert live_mem("event", "--harness", "droid") == (0, "", "")
    feed(monkeypatch, droid_hook(path, "Stop", message_id="r1"))
    assert live_mem("event", "--harness", "droid") == (0, "", "")

    # Droid appends a non-record entry (e.g., todo_state or hook log) that yields 0 records.
    todo = {"type": "todo_state", "id": "todo-1", "todos": []}
    write_transcript(path, turn(1, outcome=False), [todo])
    mtime = time.time() + 5
    os.utime(path, (mtime, mtime))

    seen: dict[tuple[str, str], tuple[int, int]] = {}
    key = (ids.session_id("factory-droid", path.stem), str(path))
    # Still within settle window -> deferred and not cached in seen_stats.
    deferred = catch_up_transcripts(
        live_cfg, settle_seconds=10.0, seen_stats=seen, now_ts=mtime + 1.0
    )
    assert deferred.imported == 0
    assert key not in seen

    # Once settled, parsed once (0 new records) and cached so repeated polls skip it.
    first = catch_up_transcripts(
        live_cfg, settle_seconds=10.0, seen_stats=seen, now_ts=mtime + 20.0
    )
    assert first.imported == 0
    assert first.errors == []
    assert key in seen

    # Overwrite with invalid JSON of the exact same byte length and preserve (atime_ns, mtime_ns).
    # If the second poll re-opened the file, DroidAdapter would emit a capture_error record.
    st = path.stat()
    path.write_bytes(b"{" * st.st_size)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))

    second = catch_up_transcripts(
        live_cfg, settle_seconds=10.0, seen_stats=seen, now_ts=mtime + 80.0
    )
    assert second.checked >= 1
    assert second.imported == 0
    assert second.errors == []
    assert "capture_error" not in kinds_of(live_client, path.stem)

    # When a real outcome lands later, stat signature changes and it imports cleanly.
    write_transcript(path, turn(1))
    mtime2 = mtime + 90.0
    os.utime(path, (mtime2, mtime2))
    third = catch_up_transcripts(
        live_cfg, settle_seconds=10.0, seen_stats=seen, now_ts=mtime2 + 20.0
    )
    assert third.imported == 1
    assert kinds_of(live_client, path.stem)["outcome"] == 1
