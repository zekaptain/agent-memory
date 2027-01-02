"""Spool and pipeline: outage handling, replay, bad lines, redaction on replay."""

from __future__ import annotations

import json
import os
import socket
import threading
import time
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from agent_memory.capture import ids
from agent_memory.capture.pipeline import catch_up_transcripts, deliver, replay_spool
from agent_memory.capture.record import Record, SessionInfo
from agent_memory.capture.spool import DONE_KEEP_DAYS, Spool
from agent_memory.db import AgentMemoryError, MemoryClient, MemoryServer, sql_literal

NOW = datetime(2026, 10, 25, 12, 0, tzinfo=UTC)


def rec(hsid: str, key: str, **over: Any) -> Record:
    base: dict[str, Any] = {
        "agent_id": "factory-droid",
        "harness_session_id": hsid,
        "kind": "user_msg",
        "ts": NOW,
        "source_key": key,
        "content": f"msg {key}",
    }
    return Record(**{**base, **over})


def test_spool_layout_path_sanitization_and_claim_retry(tmp_path):
    spool = Spool(tmp_path / "spool")
    paths = spool.append([rec("s/1", "a"), rec("s/1", "b"), rec("other", "c", agent_id="amp")])
    assert sorted(p.relative_to(spool.root).as_posix() for p in paths) == [
        "amp/other.jsonl",
        "factory-droid/s_1.jsonl",
    ]
    assert (paths[0].stat().st_mode & 0o777) == 0o600
    status = {s.agent_id: (s.files, s.lines) for s in spool.status()}
    assert status == {"amp": (1, 1), "factory-droid": (1, 2)}
    pending = spool.pending()
    assert [(f.agent_id, f.harness_session_id) for f in pending] == [
        ("amp", "other"),
        ("factory-droid", "s_1"),
    ]
    done = spool.mark_done(pending[0])
    assert done.parent == spool.done_dir / "amp"
    assert spool.status()[0].agent_id == "factory-droid"
    old = time.time() - 40 * 86400
    os.utime(done, (old, old))
    assert spool.purge_done(30) == [done]

    for idx, name in enumerate((".", "..")):
        dot_spool = Spool(tmp_path / f"dots-{idx}" / "home" / "spool")
        (waiting,) = dot_spool.append([rec("s-1", "a", agent_id=name)])
        assert waiting == dot_spool.root / "_" / "s-1.jsonl"
        assert (
            dot_spool.write_failed(name, "s-1", ["{}"]) == dot_spool.failed_dir / "_" / "s-1.jsonl"
        )
        assert [f.path for f in dot_spool.pending()] == [waiting]

    claim_spool = Spool(tmp_path / "claim" / "spool")
    kept = claim_spool.failed_dir / "factory-droid" / f"s-1.claim-{'0' * 32}.jsonl"
    kept.parent.mkdir(parents=True)
    kept.write_text(rec("s-1", "a").to_json() + "\n")
    assert claim_spool.retry_failed() == (1, 1)
    assert [file.path for file in claim_spool.pending()] == [
        claim_spool.path_for("factory-droid", "s-1")
    ]


def test_deliver_spools_on_outage_and_timeout(down_cfg):
    delivery = deliver(
        down_cfg, [rec("d-1", "a", content="token ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghij0123")]
    )
    assert delivery.written is None
    assert delivery.error is not None
    assert "Cannot connect" in delivery.error
    (path,) = delivery.spooled
    text = path.read_text()
    assert "ghp_" not in text  # redacted before it touches disk
    assert "[REDACTED:github_token]" in text

    release = threading.Event()
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(4)
    port = srv.getsockname()[1]

    def accept_and_hold() -> None:
        conns: list[socket.socket] = []
        try:
            while not release.is_set():
                try:
                    conn, _ = srv.accept()
                except OSError:
                    break
                conns.append(conn)
            release.wait(timeout=5.0)
        finally:
            for conn in conns:
                conn.close()

    holder = threading.Thread(target=accept_and_hold, daemon=True)
    holder.start()
    try:
        slow_cfg = replace(down_cfg, port=port)
        delivery = deliver(slow_cfg, [rec("d-2", "a")], deadline=0.05)
        assert delivery.written is None
        assert delivery.spooled
        assert delivery.error == "timed out waiting for the server"
    finally:
        release.set()
        srv.close()


def test_spool_only_skips_the_server(live_cfg, live_client):
    delivery = deliver(live_cfg, [rec("so-1", "a")], spool_only=True)
    assert delivery.spooled
    assert delivery.written is None
    sid = ids.session_id("factory-droid", "so-1")
    assert live_client.query(
        f"SELECT count(*) FROM sessions WHERE session_id = {sql_literal(sid)}"
    )[1] == [(0,)]


def test_replay_lands_redacts_and_archives_files(down_cfg):
    deliver(down_cfg, [rec("r-1", "a"), rec("r-1", "b")])
    deliver(down_cfg, [rec("r-2", "c", agent_id="amp")])
    spool = Spool(down_cfg.spool_dir)
    server = MemoryServer(down_cfg, export_interval_hours=0)
    server.start()
    try:
        result = replay_spool(down_cfg)
        assert (result.files, result.inserted, result.skipped, result.failed_lines) == (2, 5, 0, 0)
        with MemoryClient.from_config(down_cfg) as client:
            assert client.query("SELECT count(*) FROM events")[1] == [(3,)]
        again = replay_spool(down_cfg)
        assert again.files == 0
        assert spool.pending() == []
        assert len(list(spool.done_dir.rglob("*.jsonl"))) == 2

        # Replay applies redaction rules to records spooled directly before replay.
        spool.append([rec("r-late", "a", content="password: hunter2hunter2")])
        replay_spool(down_cfg)
        late_sid = ids.session_id("factory-droid", "r-late")
        with MemoryClient.from_config(down_cfg) as client:
            got = client.query(
                f"SELECT content, redactions FROM events WHERE session_id = {sql_literal(late_sid)}"
            )[1]
        assert got == [("password=[REDACTED:generic_assignment]", 1)]
    finally:
        server.stop()
    assert spool.pending() == []
    assert len(list(spool.done_dir.rglob("*.jsonl"))) == 3


def aged(path: Path, days: float) -> Path:
    """Make a file look as if it was last written that many days ago."""
    then = time.time() - days * 86400
    os.utime(path, (then, then))
    return path


def replayed(spool: Spool, hsid: str, days: float) -> Path:
    """A file that a replay moved to done/ that many days ago."""
    spool.append([rec(hsid, "a")])
    (file,) = spool.pending()
    return aged(spool.mark_done(file), days)


def test_replay_done_retention_and_purge_rules(down_cfg):
    """Replay purges old done/ files even when empty, and measures retention from replay time."""
    spool = Spool(down_cfg.spool_dir)
    # Nothing to deliver asks nothing of the ledger, so it purges even with no server running.
    empty_old = replayed(spool, "r-empty-old", DONE_KEEP_DAYS + 1)
    empty_result = replay_spool(down_cfg)
    assert (empty_result.files, empty_result.purged) == (0, 1)
    assert not empty_old.exists()

    old = replayed(spool, "r-old", DONE_KEEP_DAYS + 1)
    recent = replayed(spool, "r-recent", DONE_KEEP_DAYS - 1)
    spool.append([rec("r-now", "a")])
    server = MemoryServer(down_cfg, export_interval_hours=0)
    server.start()
    try:
        result = replay_spool(down_cfg)
        assert (result.files, result.purged) == (1, 1)
        assert not old.exists()
        assert recent.exists()
        assert len(list(spool.done_dir.rglob("*.jsonl"))) == 2

        # A file is kept from its replay time however long it waited in the spool.
        (waiting,) = spool.append([rec("r-waited", "a")])
        aged(waiting, 3 * DONE_KEEP_DAYS)
        waited_result = replay_spool(down_cfg)
        assert (waited_result.files, waited_result.purged) == (1, 0)
        assert len(list(spool.done_dir.rglob("*.jsonl"))) == 3
    finally:
        server.stop()


def test_replay_keeps_bad_and_wrong_shape_lines_as_capture_errors(down_cfg):
    spool = Spool(down_cfg.spool_dir)
    (path,) = spool.append([rec("r-bad", "ok")])
    with path.open("a") as fh:
        fh.write("this is not a record\n")
        fh.write(
            '{"v": 1, "agent_id": "factory-droid", "harness_session_id": "r-bad", '
            '"kind": "nope", "ts": "2026-01-01T00:00:00Z", "source_key": "k"}\n'
        )
    server = MemoryServer(down_cfg, export_interval_hours=0)
    server.start()
    try:
        result = replay_spool(down_cfg)
        assert result.files == 1
        assert result.failed_lines == 2
        assert result.inserted == 4  # 1 session + 1 good event + 2 capture_error events
        failed = result.failed_paths[0]
        assert failed.parent == spool.failed_dir / "factory-droid"
        assert failed.read_text().count("\n") == 2
        bad_sid = ids.session_id("factory-droid", "r-bad")
        with MemoryClient.from_config(down_cfg) as client:
            got = client.query(
                "SELECT content, payload::JSON::VARCHAR FROM events "
                f"WHERE session_id = {sql_literal(bad_sid)} AND kind = 'capture_error' "
                "ORDER BY content"
            )[1]
        assert len(got) == 2
        assert any("not JSON" in c for c, _ in got)
        assert any("unknown event kind" in c for c, _ in got)
        assert all('"line":' in p for _, p in got)

        for idx, field in enumerate(
            (
                '"payload": "not an object"',
                '"content": {"not": "text"}',
                '"memory": ["not an object"]',
            )
        ):
            hsid = f"r-shape-{idx}"
            (shape_path,) = spool.append([rec(hsid, "ok")])
            with shape_path.open("a") as fh:
                fh.write(
                    f'{{"v": 1, "agent_id": "factory-droid", "harness_session_id": "{hsid}", '
                    f'"kind": "note", "ts": "2026-01-01T00:00:00Z", "source_key": "k", {field}}}\n'
                )
            shape_res = replay_spool(down_cfg)
            assert shape_res.failed_lines == 1
            shape_sid = ids.session_id("factory-droid", hsid)
            with MemoryClient.from_config(down_cfg) as client:
                kinds = client.query(
                    "SELECT kind, count(*) FROM events "
                    f"WHERE session_id = {sql_literal(shape_sid)} GROUP BY kind ORDER BY kind"
                )[1]
            assert kinds == [("capture_error", 1), ("user_msg", 1)]
            assert spool.pending() == []
    finally:
        server.stop()


def test_replay_isolates_poison_and_writer_breaking_records(down_cfg):
    spool = Spool(down_cfg.spool_dir)
    good = rec("r-poison", "good")
    poison = rec("r-poison", "bad", memory={"content": "", "type": "fact"})
    spool.append([good, poison])
    server = MemoryServer(down_cfg, export_interval_hours=0)
    server.start()
    try:
        result = replay_spool(down_cfg)
        assert result.failed_lines == 1
        assert result.errors
        poison_sid = ids.session_id("factory-droid", "r-poison")
        with MemoryClient.from_config(down_cfg) as client:
            kinds = client.query(
                "SELECT kind, count(*) FROM events "
                f"WHERE session_id = {sql_literal(poison_sid)} GROUP BY kind ORDER BY kind"
            )[1]
        assert kinds == [("capture_error", 1), ("user_msg", 1)]
        assert len(list(spool.failed_dir.rglob("*.jsonl"))) == 1

        odd = rec("r-odd", "odd", kind="memory_write", memory={"content": "x", "metadata": "oops"})
        spool.append([rec("r-odd", "good"), odd])
        odd_res = replay_spool(down_cfg)
        assert odd_res.failed_lines == 1
        assert any("AttributeError" in error for error in odd_res.errors)
        odd_sid = ids.session_id("factory-droid", "r-odd")
        with MemoryClient.from_config(down_cfg) as client:
            odd_kinds = client.query(
                "SELECT kind, count(*) FROM events "
                f"WHERE session_id = {sql_literal(odd_sid)} GROUP BY kind ORDER BY kind"
            )[1]
        assert odd_kinds == [("capture_error", 1), ("user_msg", 1)]
    finally:
        server.stop()
    assert spool.pending() == []
    assert len(list(spool.failed_dir.rglob("*.jsonl"))) == 2


def test_two_hooks_racing_on_a_new_session_lose_nothing(live_cfg, live_client):
    hsid = "d-race"
    barrier = threading.Barrier(2)
    held: set[int] = set()

    class BarrierClient(MemoryClient):
        def insert(self, rows_by_table):
            if id(self) not in held:
                held.add(id(self))
                barrier.wait(10)
            return super().insert(rows_by_table)

    hooks = {
        "SessionStart": rec(hsid, "start", kind="session_start", payload={"hook": "SessionStart"}),
        "UserPromptSubmit": rec(hsid, "m1", payload={"hook": "UserPromptSubmit"}),
    }
    deliveries: dict[str, Any] = {}

    def run(name: str) -> None:
        try:
            deliveries[name] = deliver(
                live_cfg, [hooks[name]], deadline=30, client_factory=BarrierClient.from_config
            )
        except Exception as exc:
            deliveries[name] = exc

    threads = [threading.Thread(target=run, args=(name,)) for name in hooks]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(40)
    for name in hooks:
        delivery = deliveries[name]
        assert getattr(delivery, "written", None) is not None, (name, delivery)
        assert (delivery.written.rejected, delivery.spooled, delivery.failed_paths) == ([], [], [])
    sid = ids.session_id("factory-droid", hsid)
    assert live_client.query(
        f"SELECT kind FROM events WHERE session_id = {sql_literal(sid)} ORDER BY kind"
    )[1] == [("session_start",), ("user_msg",)]


def test_deliver_rejected_records_partial_full_and_dedup(live_cfg, live_client, tmp_path):
    # Partial rejection keeps rejected record in failed/ and writes the rest.
    hsid = "d-rejected"
    poison = rec(hsid, "bad", kind="memory_write", memory={"content": "", "type": "fact"})
    delivery = deliver(live_cfg, [rec(hsid, "good"), poison], deadline=10)
    assert delivery.written is not None
    assert delivery.spooled == []
    assert [r.index for r in delivery.written.rejected] == [1]
    (kept,) = delivery.failed_paths
    assert kept == Spool(live_cfg.spool_dir).failed_dir / "factory-droid" / f"{hsid}.jsonl"
    assert [Record.from_json(line).source_key for line in kept.read_text().splitlines()] == ["bad"]
    sid = ids.session_id("factory-droid", hsid)
    events = live_client.query(
        f"SELECT kind, content FROM events WHERE session_id = {sql_literal(sid)} ORDER BY kind"
    )[1]
    assert [kind for kind, _ in events] == ["capture_error", "user_msg"]
    assert "no content" in events[0][1]

    # Repeated rejection of the same record deduplicates in failed/.
    spool = Spool(tmp_path / "spool")
    first = spool.write_failed("factory-droid", "s-1", ["one", "two", "two"])
    assert spool.write_failed("factory-droid", "s-1", ["two", "three"]) == first
    assert first is not None
    assert first.read_text().splitlines() == ["one", "two", "three"]

    hsid_again = "d-rejected-again"
    poison_again = rec(
        hsid_again, "bad", kind="memory_write", memory={"content": "", "type": "fact"}
    )
    worse = rec(hsid_again, "worse", kind="memory_write", memory={"content": "", "type": "fact"})
    once = deliver(live_cfg, [poison_again], deadline=10)
    again = deliver(live_cfg, [poison_again, worse], deadline=10)
    assert once.failed_paths == again.failed_paths
    (kept_again,) = again.failed_paths
    assert [Record.from_json(line).source_key for line in kept_again.read_text().splitlines()] == [
        "bad",
        "worse",
    ]
    sid_again = ids.session_id("factory-droid", hsid_again)
    assert live_client.query(
        f"SELECT count(*) FROM events WHERE session_id = {sql_literal(sid_again)} "
        "AND kind = 'capture_error'"
    )[1] == [(2,)]

    # A delivery refused entirely is still kept in failed/ with its capture_error.
    hsid_all = "d-all-rejected"
    poison_all = rec(hsid_all, "bad", kind="memory_write", memory={"content": ""})
    delivery_all = deliver(live_cfg, [poison_all], deadline=10)
    assert delivery_all.written is not None
    assert delivery_all.spooled == []
    (kept_all,) = delivery_all.failed_paths
    assert kept_all.read_text().count("\n") == 1
    sid_all = ids.session_id("factory-droid", hsid_all)
    assert live_client.query(f"SELECT kind FROM events WHERE session_id = {sql_literal(sid_all)}")[
        1
    ] == [("capture_error",)]


def test_a_capture_error_the_ledger_cannot_take_is_spooled(live_cfg, live_client):
    hsid = "d-unreported"

    class FailCaptureErrorClient(MemoryClient):
        def insert(self, rows_by_table):
            pairs = (
                list(rows_by_table.items())
                if isinstance(rows_by_table, dict)
                else list(rows_by_table)
            )
            if any(
                table == "events" and any(r.get("kind") == "capture_error" for r in rs)
                for table, rs in pairs
            ):
                raise AgentMemoryError("synthetic outage")
            return super().insert(pairs)

    poison = rec(hsid, "bad", kind="memory_write", memory={"content": ""})
    delivery = deliver(
        live_cfg,
        [rec(hsid, "good"), poison],
        deadline=10,
        client_factory=FailCaptureErrorClient.from_config,
    )
    assert delivery.written is not None
    assert len(delivery.failed_paths) == 1
    assert len(delivery.spooled) == 1
    assert "synthetic outage" in (delivery.error or "")
    sid = ids.session_id("factory-droid", hsid)
    kinds = f"SELECT kind FROM events WHERE session_id = {sql_literal(sid)} ORDER BY kind"
    assert live_client.query(kinds)[1] == [("user_msg",)]
    assert replay_spool(live_cfg).failed_lines == 0
    assert live_client.query(kinds)[1] == [("capture_error",), ("user_msg",)]


def test_rejected_records_return_to_the_spool_on_request(down_cfg):
    spool = Spool(down_cfg.spool_dir)
    memory = rec("r-retry", "m", kind="memory_write", memory={"content": "arrives late"})
    mid = ids.memory_id(memory.agent_id, memory.harness_session_id, memory.source_key)
    action = rec(
        "r-retry", "a", kind="memory_write", action={"memory_id": mid, "action": "confirm"}
    )
    spool.append([action])
    server = MemoryServer(down_cfg, export_interval_hours=0)
    server.start()
    try:
        # The action names a memory the ledger has not seen yet.
        assert replay_spool(down_cfg).failed_lines == 1
        assert [(s.agent_id, s.files, s.lines) for s in spool.rejected()] == [
            ("factory-droid", 1, 1)
        ]
        assert spool.retry_failed() == (1, 1)
        assert spool.rejected() == []
        assert [(s.agent_id, s.lines) for s in spool.status()] == [("factory-droid", 1)]
        spool.append([memory])
        assert replay_spool(down_cfg).failed_lines == 0
        with MemoryClient.from_config(down_cfg) as client:
            assert client.query(
                f"SELECT action FROM memory_actions WHERE memory_id = {sql_literal(mid)}"
            )[1] == [("confirm",)]
    finally:
        server.stop()
    assert spool.retry_failed() == (0, 0)


def test_catch_up_transcripts_handles_errors_healthy_siblings_and_stop(down_cfg, tmp_path):
    transcripts_dir = tmp_path / "transcripts"
    transcripts_dir.mkdir()

    # 1. Healthy Droid transcript
    good_hsid = "cu-good"
    good_path = transcripts_dir / f"{good_hsid}.jsonl"
    good_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "type": "session_start",
                        "id": good_hsid,
                        "timestamp": "2026-10-25T12:00:00Z",
                        "cwd": "/tmp/demo",
                    }
                ),
                json.dumps(
                    {
                        "type": "message",
                        "id": "m1",
                        "timestamp": "2026-10-25T12:00:01Z",
                        "message": {
                            "role": "user",
                            "content": [{"type": "text", "text": "hello from catch up"}],
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # 2. Temporarily unreadable transcript (stat succeeds, open raises PermissionError)
    unreadable_hsid = "cu-unreadable"
    unreadable_path = transcripts_dir / f"{unreadable_hsid}.jsonl"
    unreadable_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "type": "session_start",
                        "id": unreadable_hsid,
                        "timestamp": "2026-10-25T12:00:30Z",
                    }
                ),
                json.dumps(
                    {
                        "type": "message",
                        "id": "m-unreadable",
                        "timestamp": "2026-10-25T12:00:31Z",
                        "message": {
                            "role": "user",
                            "content": [{"type": "text", "text": "recovered after chmod"}],
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    unreadable_path.chmod(0o000)

    # 3. Corrupt non-UTF-8 transcript file
    corrupt_hsid = "cu-corrupt"
    corrupt_path = transcripts_dir / f"{corrupt_hsid}.jsonl"
    corrupt_path.write_bytes(b"\xff\xfe\xfd not valid utf-8\n")

    # 4. Second healthy transcript used to verify cooperative stop cancellation
    stopped_hsid = "cu-stopped"
    stopped_path = transcripts_dir / f"{stopped_hsid}.jsonl"
    stopped_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "type": "session_start",
                        "id": stopped_hsid,
                        "timestamp": "2026-10-25T12:01:00Z",
                    }
                ),
                json.dumps(
                    {
                        "type": "message",
                        "id": "m-stop",
                        "timestamp": "2026-10-25T12:01:01Z",
                        "message": {
                            "role": "user",
                            "content": [{"type": "text", "text": "deferred by stop"}],
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    server = MemoryServer(down_cfg, export_interval_hours=0)
    server.start()
    try:
        deliver(
            down_cfg,
            [
                rec(
                    hsid,
                    "start",
                    kind="session_start",
                    session=SessionInfo(metadata={"transcript_path": str(path)}),
                )
                for hsid, path in (
                    (good_hsid, good_path),
                    (unreadable_hsid, unreadable_path),
                    (corrupt_hsid, corrupt_path),
                )
            ],
            deadline=10,
        )

        seen_stats: dict[tuple[str, str], tuple[int, int]] = {}
        first = catch_up_transcripts(down_cfg, seen_stats=seen_stats)
        assert first.checked == 3
        assert first.imported == 1
        assert first.events >= 1
        assert len(first.errors) == 2
        assert any("PermissionError" in e for e in first.errors)
        assert any("UnicodeDecodeError" in e for e in first.errors)

        with MemoryClient.from_config(down_cfg) as client:
            good_sid = ids.session_id("factory-droid", good_hsid)
            assert client.query(
                "SELECT content FROM events "
                f"WHERE session_id = {sql_literal(good_sid)} AND kind = 'user_msg'"
            )[1] == [("hello from catch up",)]

        # Transient error was NOT cached in seen_stats, so once readable it imports cleanly,
        # while the unchanged good and corrupt files are skipped via seen_stats.
        unreadable_path.chmod(0o600)
        second = catch_up_transcripts(down_cfg, seen_stats=seen_stats)
        assert second.imported == 1
        assert second.errors == []
        with MemoryClient.from_config(down_cfg) as client:
            unreadable_sid = ids.session_id("factory-droid", unreadable_hsid)
            assert client.query(
                "SELECT content FROM events "
                f"WHERE session_id = {sql_literal(unreadable_sid)} AND kind = 'user_msg'"
            )[1] == [("recovered after chmod",)]

        # Cooperative stop event cancels before importing a newly due transcript.
        deliver(
            down_cfg,
            [
                rec(
                    stopped_hsid,
                    "start",
                    kind="session_start",
                    session=SessionInfo(metadata={"transcript_path": str(stopped_path)}),
                )
            ],
            deadline=10,
        )
        stop = threading.Event()
        stop.set()
        cancelled = catch_up_transcripts(down_cfg, seen_stats=seen_stats, stop=stop)
        assert cancelled.checked == 4
        assert cancelled.imported == 0
        assert cancelled.events == 0

        resumed = catch_up_transcripts(down_cfg, seen_stats=seen_stats)
        assert resumed.imported == 1
        assert resumed.events >= 1
        with MemoryClient.from_config(down_cfg) as client:
            stopped_sid = ids.session_id("factory-droid", stopped_hsid)
            assert client.query(
                "SELECT content FROM events "
                f"WHERE session_id = {sql_literal(stopped_sid)} AND kind = 'user_msg'"
            )[1] == [("deferred by stop",)]
    finally:
        unreadable_path.chmod(0o600)
        server.stop()
