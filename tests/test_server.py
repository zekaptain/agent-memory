"""End to end over Quack: a real server on a free port, real clients."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import duckdb
import pytest

from agent_memory import db
from agent_memory.config import Config, ConfigError
from agent_memory.db import (
    ALL_TABLES,
    MEMORY_LIMIT,
    AgentMemoryError,
    MemoryClient,
    MemoryServer,
    MessageFtsRefreshResult,
    export_snapshot,
    initialize_home,
    open_direct,
    prune_snapshots,
    sql_literal,
)
from agent_memory.smoke import free_port, run_checks
from tests.support import seed_migrations_through


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    cfg = Config(home=tmp_path_factory.mktemp("served") / "home", port=free_port())
    initialize_home(cfg)
    server = MemoryServer(cfg, export_interval_hours=0)
    server.start()
    yield cfg, server
    server.stop()


@pytest.fixture
def client(served):
    cfg, _ = served
    with MemoryClient.from_config(cfg) as c:
        yield c


@pytest.fixture
def session_id(client):
    sid = client.new_ids()[0]
    client.insert(
        {
            "sessions": [
                {
                    "session_id": sid,
                    "agent_id": "oh-my-pi",
                    "capture_completeness": "full",
                    "started_at": datetime.now(UTC),
                }
            ]
        }
    )
    return sid


def event(session_id: str, seq: int, **extra) -> dict:
    return {
        "event_id": extra.pop("event_id", None) or _uuid(),
        "session_id": session_id,
        "seq": seq,
        "kind": "note",
        "ts": datetime.now(UTC),
        **extra,
    }


def _uuid() -> str:
    import uuid

    return str(uuid.uuid4())


def test_smoke_checks_pass(client, tmp_path):
    failed = [c for c in run_checks(client, write=True, export_dir=tmp_path) if not c.ok]
    assert failed == []


def test_client_insert_round_trip_defaults_and_validation(client, session_id):
    a, b = _uuid(), _uuid()
    client.insert(
        {
            "events": [
                event(session_id, 1, event_id=a, truncated=True),
                event(session_id, 2, event_id=b),
            ]
        }
    )
    rows = client.query(
        "SELECT event_id::VARCHAR, truncated, redactions, recorded_at IS NOT NULL FROM events "
        f"WHERE session_id = {sql_literal(session_id)} ORDER BY seq"
    )[1]
    assert rows == [(a, True, 0, True), (b, False, 0, True)]

    payload = {"hook": "PostToolUse", "args": [1, "two", None], "nested": {"ok": True, "n": 1.5}}
    eid = _uuid()
    client.insert({"events": [event(session_id, 3, event_id=eid, payload=payload)]})
    stored = client.query(
        f"SELECT payload::JSON::VARCHAR FROM events WHERE event_id = {sql_literal(eid)}"
    )[1][0][0]
    assert json.loads(stored) == payload

    with pytest.raises(AgentMemoryError, match="not writable"):
        client.insert({"agents": [{"agent_id": "letta-code"}]})

    with pytest.raises(AgentMemoryError, match="no column"):
        client.insert({"events": [event(session_id, 4, bogus="x")]})


def test_concurrent_writers_all_land(served, session_id):
    cfg, _ = served
    writers, per_writer = 4, 10
    errors: list[BaseException] = []

    def write(n: int) -> None:
        try:
            with MemoryClient.from_config(cfg) as c:
                for i in range(per_writer):
                    c.insert({"events": [event(session_id, n * 100 + i)]})
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=write, args=(n,)) for n in range(writers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    assert errors == []
    with MemoryClient.from_config(cfg) as c:
        count = c.query(
            f"SELECT count(*) FROM events WHERE session_id = {sql_literal(session_id)}"
        )[1][0][0]
    assert count == writers * per_writer


def test_server_security_lock_token_redaction_and_attached_catalog_policy(served, client):
    cfg, server = served
    with pytest.raises(duckdb.Error, match="lock"):
        server.con.execute("SET enable_external_access = true")

    with pytest.raises(AgentMemoryError, match="Cannot connect"):
        MemoryClient(cfg.uri, "not-the-token-" * 3)

    token = "SECRET-TOKEN-THAT-MUST-NOT-LEAK-0123456789"
    for uri in ("quack:localhost:1", "quack:local host:1", "quack:localhost:notaport", None):
        with pytest.raises(AgentMemoryError) as info:
            MemoryClient(uri or cfg.uri, token)
        assert token not in str(info.value)
        assert token not in str(info.value.__cause__)

    for sql in ATTACHED_PATH_ATTEMPTS:
        with pytest.raises(duckdb.Error, match="Authorization failed"):
            client.con.execute(sql)


def test_direct_open_while_serving_reports_the_lock(served):
    cfg, _ = served
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "agent_memory.cli",
            "--home",
            str(cfg.home),
            "sql",
            "--direct",
            "SELECT 1",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 1
    assert "locked by another process" in proc.stderr


def test_server_and_direct_export_completeness_and_retention(served, cfg, tmp_path):
    """It kept 14, which were three quarters of what a home took on disk, and each holds
    all that the ones before it do."""
    served_cfg, server = served
    path = server.export()
    assert sorted(p.stem for p in path.iterdir()) == sorted(ALL_TABLES)
    assert (served_cfg.export_dir / "latest").resolve() == path.resolve()

    paths = [server.export() for _ in range(3)]
    kept = sorted(p.name for p in served_cfg.export_dir.iterdir() if p.name != "latest")
    assert kept == [p.name for p in paths[1:]]
    assert (served_cfg.export_dir / "latest").resolve() == paths[-1].resolve()

    out = tmp_path / "exports"
    out.mkdir()
    con = open_direct(cfg.db_path, read_only=True)
    try:
        direct_paths = [export_snapshot(con, out, keep=2) for _ in range(3)]
    finally:
        con.close()
    remaining = sorted(p.name for p in out.iterdir() if p.name != "latest")
    assert remaining == sorted(p.name for p in direct_paths[1:])
    assert (out / "latest").resolve() == direct_paths[-1].resolve()
    assert prune_snapshots(out, 0) == sorted(direct_paths[1:])
    assert (out / "latest").is_symlink()


def written_to_during_export(
    cfg: Config, *, times: int = 1
) -> tuple[Callable[[str, int], None], list[str]]:
    """A per-table callback that grows the ledger right after `sessions` is copied, and the
    session IDs a second client adds (each with one event)."""
    added: list[str] = []
    left = times

    def on_table_copied(table: str, _count: int) -> None:
        nonlocal left
        if left and table == "sessions":
            left -= 1
            with MemoryClient.from_config(cfg) as other:
                sid = other.new_ids()[0]
                session = {
                    "session_id": sid,
                    "agent_id": "human",
                    "capture_completeness": "full",
                    "started_at": datetime.now(UTC),
                }
                other.insert([("sessions", [session]), ("events", [event(sid, 1)])])
            added.append(sid)

    return on_table_copied, added


def exported(path: Path) -> tuple[set[str], int]:
    """The sessions in an export, and how many of its events belong to none of them."""
    sessions, events = (sql_literal(str(path / f"{t}.parquet")) for t in ("sessions", "events"))
    con = duckdb.connect()
    try:
        ids = con.execute(f"SELECT session_id::VARCHAR FROM read_parquet({sessions})").fetchall()
        orphans = con.execute(
            f"SELECT count(*) FROM read_parquet({events}) WHERE session_id NOT IN "
            f"(SELECT session_id FROM read_parquet({sessions}))"
        ).fetchone()
    finally:
        con.close()
    assert orphans is not None
    return {row[0] for row in ids}, orphans[0]


def test_export_consistency_under_concurrent_writes(served, client, tmp_path):
    """Each table was copied by its own statement. A session and its event written while the
    export ran left the event in the files and its session out of them."""
    cfg, server = served
    assert server.con is not None
    server_cb, server_added = written_to_during_export(cfg)
    sessions, orphans = exported(
        export_snapshot(server.con, cfg.export_dir.resolve(), on_table_copied=server_cb)
    )
    assert len(server_added) == 1
    assert orphans == 0
    assert server_added[0] not in sessions

    retry_dir = tmp_path / "client-retry"
    retry_dir.mkdir()
    retry_cb, retry_added = written_to_during_export(cfg)
    retry_sessions, retry_orphans = exported(client.export(retry_dir, on_table_copied=retry_cb))
    assert retry_orphans == 0
    assert retry_added[0] in retry_sessions

    abort_dir = tmp_path / "client-abort"
    abort_dir.mkdir()
    previous = client.export(abort_dir)
    abort_cb, abort_added = written_to_during_export(cfg, times=db.EXPORT_ATTEMPTS)
    with pytest.raises(AgentMemoryError, match="written to during each of 3 attempts"):
        client.export(abort_dir, on_table_copied=abort_cb)
    assert len(abort_added) == db.EXPORT_ATTEMPTS
    assert (abort_dir / "latest").resolve() == previous.resolve()
    assert not list(abort_dir.glob(".tmp-*"))
    assert exported(client.export(abort_dir))[1] == 0


def test_server_refuses_pending_migrations(tmp_path):
    legacy = Config(home=tmp_path / "pending-home", port=free_port())
    legacy.home.mkdir()
    legacy.token_path.write_text("a" * 64 + "\n", encoding="utf-8")
    legacy.token_path.chmod(0o600)
    con = open_direct(legacy.db_path)
    try:
        seed_migrations_through(con, 1)
    finally:
        con.close()
    with pytest.raises(AgentMemoryError, match="Pending migrations:"):
        MemoryServer(legacy).start()


# The attached-catalog path (no CONNECT) must be authorized by the server too;
# WRITABLE_TABLES in the client is a convenience, not the boundary.
ATTACHED_PATH_ATTEMPTS = [
    "INSERT INTO mem.main.agents SELECT * FROM mem.main.agents WHERE false",
    "INSERT INTO mem.main.schema_migrations VALUES (99, 'x', 'y', now())",
    "INSERT INTO mem.main._append_only_guard VALUES ('x')",
    "UPDATE mem.main.agents SET notes = 'x' WHERE agent_id = 'human'",
    "DELETE FROM mem.main.agents WHERE agent_id = 'human'",
    "DROP TABLE mem.main.context_links",
    "CREATE TABLE mem.main.evil (x INTEGER)",
    "CREATE OR REPLACE MACRO mem.main.mem_authorize(a, b) AS true",
    "CREATE OR REPLACE VIEW mem.main.active_memories AS SELECT * FROM mem.main.memories",
    "ALTER TABLE mem.main.events ADD COLUMN evil INTEGER",
]


def test_server_memory_limit_default_override_and_invalid_refusal(served, cfg):
    """DuckDB's own limit is 80% of the machine's memory, and it keeps what it has read until
    it holds that much."""
    _, served_server = served
    con = duckdb.connect()
    try:
        con.execute(f"SET memory_limit = {sql_literal(MEMORY_LIMIT)}")
        expected = con.execute("SELECT current_setting('memory_limit')").fetchall()
    finally:
        con.close()
    assert (
        served_server.con.execute("SELECT current_setting('memory_limit')").fetchall() == expected
    )
    with duckdb.connect() as default_con:
        assert expected != default_con.execute("SELECT current_setting('memory_limit')").fetchall()

    bad_server = MemoryServer(cfg, export_interval_hours=0, memory_limit="lots")
    with pytest.raises(AgentMemoryError, match="'lots' is not a memory limit"):
        bad_server.start()
    assert bad_server.con is None
    with pytest.raises(AgentMemoryError, match="Is `mem serve` running"):
        MemoryClient.from_config(cfg)
    open_direct(cfg.db_path).close()  # the file is not left locked

    server = MemoryServer(cfg, export_interval_hours=0, memory_limit="256MiB")
    server.start()
    try:
        assert server.con is not None
        limit = "SELECT current_setting('memory_limit')"
        assert server.con.execute(limit).fetchall() == [("256.0 MiB",)]
        with pytest.raises(duckdb.Error, match="locked"):
            server.con.execute("SET memory_limit = '64GiB'")
        with MemoryClient.from_config(cfg) as client:
            with pytest.raises(AgentMemoryError, match="authorization policy"):
                client.query("SET memory_limit = '64GiB'")
            assert client.query(limit)[1] == [("256.0 MiB",)]
    finally:
        server.stop()


def test_a_server_writes_a_snapshot_of_more_events_than_it_may_hold(cfg):
    """Events went to Parquet in the order of the table, for which DuckDB holds every event
    it has read and not yet written: 15 GB and more for a million of them. A server held to
    less ran out of memory at each snapshot."""
    sid = _uuid()
    con = open_direct(cfg.db_path)
    try:
        con.execute(
            "INSERT INTO sessions (session_id, agent_id, capture_completeness, started_at) "
            "VALUES (?, 'human', 'full', now())",
            [sid],
        )
        con.execute(
            "INSERT INTO events (event_id, session_id, seq, kind, content, ts) "
            "SELECT uuidv7(), ?, i, 'note', repeat(md5(i::VARCHAR), 125), now() "
            "FROM range(30000) AS t(i)",
            [sid],
        )
    finally:
        con.close()
    server = MemoryServer(cfg, export_interval_hours=0, memory_limit="100MB")
    server.start()
    try:
        path = server.export()
    finally:
        server.stop()
    events = sql_literal(str(path / "events.parquet"))
    reader = duckdb.connect()
    try:
        copied = reader.execute(
            "SELECT count(*), count(DISTINCT event_id), sum(length(content)) "
            f"FROM read_parquet({events})"
        ).fetchall()
    finally:
        reader.close()
    assert copied == [(30_000, 30_000, 30_000 * 4_000)]


def test_a_server_removes_the_temporary_files_one_before_it_left(cfg):
    """What a query cannot hold in memory DuckDB writes to a directory beside the database,
    and removes when it closes. A server that was killed left the files, 4 GB of them from
    one killed during a snapshot, and they stayed until a later server wrote temporary
    files of its own, which it may never need to."""
    con = open_direct(cfg.db_path)
    try:
        directory = Path(con.execute("SELECT current_setting('temp_directory')").fetchall()[0][0])
    finally:
        con.close()
    directory.mkdir(exist_ok=True)
    left = directory / f"duckdb_temp_{os.getpid() + 1}_0_storage_DEFAULT-0.tmp"
    in_use = directory / f"duckdb_temp_{os.getpid()}_0_owner"
    not_duckdbs = directory / "notes.txt"
    for path in (left, in_use, not_duckdbs):
        path.write_bytes(b"x" * 4096)
    server = MemoryServer(cfg, export_interval_hours=0)
    server.start()
    try:
        assert not left.exists()
        # DuckDB names a temporary file by its process, and this process's may be in use.
        assert in_use.exists()
        assert not_duckdbs.exists()
        assert server.removed_temporary_bytes == 4096
    finally:
        server.stop()


def test_serve_forever_recovers_from_export_and_maintenance_errors(cfg):
    server = MemoryServer(cfg, export_interval_hours=1.0)
    server.start()
    errors: list[tuple[str, Exception]] = []
    exports: list[Path] = []
    stop = threading.Event()
    clock = WallClock(stop, hours=2)
    try:
        if cfg.export_dir.is_dir():
            cfg.export_dir.rmdir()
        cfg.export_dir.write_text("blocker", encoding="utf-8")

        def on_error(step: str, exc: Exception) -> None:
            errors.append((step, exc))
            if step == "export" and cfg.export_dir.is_file():
                cfg.export_dir.unlink()
                cfg.export_dir.mkdir()

        def on_export(path: Path) -> None:
            exports.append(path)
            stop.set()

        server.serve_forever(
            stop,
            on_export=on_export,
            on_error=on_error,
            poll_seconds=0,
            clock=clock,
        )
    finally:
        if cfg.export_dir.is_file():
            cfg.export_dir.unlink()
            cfg.export_dir.mkdir(exist_ok=True)
        server.stop()

    assert len(errors) == 1
    assert errors[0][0] == "export"
    assert isinstance(errors[0][1], OSError)
    assert len(exports) == 1
    assert sorted(p.stem for p in exports[0].iterdir()) == sorted(ALL_TABLES)

    maint_errors: list[tuple[str, str]] = []
    maint_stop = threading.Event()

    class FailingMaintenanceServer(MemoryServer):
        def maintain_corrections(self) -> int:
            maint_stop.set()
            raise duckdb.Error("ledger busy")

    with pytest.raises(AgentMemoryError, match="not running"):
        server.maintain_corrections()
    maint_server = FailingMaintenanceServer(cfg, export_interval_hours=0)
    maint_server.start()
    try:
        maint_server.serve_forever(
            maint_stop,
            on_error=lambda step, exc: maint_errors.append((step, str(exc))),
            poll_seconds=0.005,
        )
    finally:
        maint_server.stop()
    assert maint_errors == [("correction maintenance", "ledger busy")]


def test_serve_forever_survives_transcript_catch_up_failures(cfg, tmp_path):
    from agent_memory.adapters.droid import DroidAdapter
    from agent_memory.capture import ids
    from agent_memory.capture.pipeline import catch_up, deliver

    server = MemoryServer(
        cfg,
        export_interval_hours=0,
        transcript_poll_seconds=0.001,
        transcript_settle_seconds=0.0,
    )
    server.start()
    errors: list[tuple[str, Exception]] = []
    caught_counts: list[int] = []
    stop_event = threading.Event()
    gave_up = threading.Timer(10, stop_event.set)
    try:
        path = tmp_path / "server-catchup-retry.jsonl"
        entries = [
            {"type": "session_start", "id": path.stem, "title": "Retry session"},
            {
                "type": "message",
                "id": "p1",
                "timestamp": "2026-11-11T10:01:01Z",
                "message": {"role": "user", "content": [{"type": "text", "text": "Hi"}]},
            },
            {
                "type": "message",
                "id": "r1",
                "timestamp": "2026-11-11T10:01:02Z",
                "message": {"role": "assistant", "content": [{"type": "text", "text": "Hello"}]},
            },
        ]
        path.write_text("".join(json.dumps(e) + "\n" for e in entries), encoding="utf-8")
        adapter = DroidAdapter()
        hook_records = adapter.from_hook(
            {
                "session_id": path.stem,
                "transcript_path": str(path),
                "cwd": "/synthetic/demo",
                "hook_event_name": "SessionStart",
                "source": "startup",
            }
        )
        assert deliver(cfg, hook_records).written is not None
        assert catch_up(cfg, adapter, path.stem, path).written is not None

        entries.append(
            {
                "type": "agent_turn_outcome",
                "turnId": "p1",
                "reason": "completed",
                "resultKind": "text",
            }
        )
        path.write_text("".join(json.dumps(e) + "\n" for e in entries), encoding="utf-8")
        future = time.time() + 5
        os.utime(path, (future, future))

        # World-readable token makes MemoryClient.from_config inside catch_up_transcripts fail.
        cfg.token_path.chmod(0o644)

        def on_error(step: str, exc: Exception) -> None:
            errors.append((step, exc))
            if step == "transcript catch-up":
                cfg.token_path.chmod(0o600)

        def on_catch_up(result) -> None:
            if result.imported:
                caught_counts.append(result.imported)
                stop_event.set()

        gave_up.start()
        server.serve_forever(
            stop_event,
            on_catch_up=on_catch_up,
            on_error=on_error,
            poll_seconds=0.005,
        )
        gave_up.cancel()

        sid = ids.session_id("factory-droid", path.stem)
        with MemoryClient.from_config(cfg) as client:
            kinds = dict(
                client.query(
                    f"SELECT kind, count(*) FROM events WHERE session_id = {sql_literal(sid)} "
                    "GROUP BY kind"
                )[1]
            )
    finally:
        gave_up.cancel()
        cfg.token_path.chmod(0o600)
        server.stop()

    assert len(errors) >= 1
    assert errors[0][0] == "transcript catch-up"
    assert isinstance(errors[0][1], ConfigError)
    assert caught_counts == [1]
    assert kinds["outcome"] == 1


# When the server exports

STARTED = datetime(2026, 11, 22, 12, tzinfo=UTC)


class WallClock:
    """A wall clock a test owns. Every look at it finds a minute gone, or the hours the
    machine slept through, and it stops the server once `hours` have passed."""

    def __init__(
        self,
        stop: threading.Event,
        *,
        hours: float,
        start: float = STARTED.timestamp(),
        sleeps: dict[float, float] | None = None,
    ) -> None:
        self.start = self.now = start
        self._stop = stop
        self._end = start + hours * 3600
        # How many hours the machine sleeps, by the hour after the start at which it does.
        self._sleeps = dict(sleeps or {})

    def __call__(self) -> float:
        self.now += 60
        for after in [a for a in self._sleeps if self.now >= self.start + a * 3600]:
            self.now += self._sleeps.pop(after) * 3600
        if self.now >= self._end:
            self._stop.set()
        return self.now


def snapshot_taken(cfg: Config, at: datetime) -> Path:
    """A snapshot directory with the name of one taken then."""
    path = cfg.export_dir / at.strftime("%Y%m%dT%H%M%S%fZ")
    path.mkdir(parents=True)
    return path


def exports_began(
    cfg: Config, *, hours: float, sleeps: dict[float, float] | None = None, failures: int = 0
) -> list[int]:
    """The minutes after a server started at which each of its exports began. The server
    has the interval it is given by default, 24 hours, and its first exports fail as many
    times as `failures` says."""
    stop = threading.Event()
    clock = WallClock(stop, hours=hours, sleeps=sleeps)
    began: list[int] = []

    class Server(MemoryServer):
        def export(self) -> Path:
            began.append(round((clock.now - clock.start) / 60))
            if len(began) <= failures:
                raise OSError("disk full")
            return Path("/snapshot")

    Server(cfg).serve_forever(stop, poll_seconds=0, clock=clock)
    return began


def test_export_schedule_intervals_sleep_and_retry(tmp_path):
    """The interval runs from the newest snapshot, counts wall-clock sleep, and retries failures
    after EXPORT_RETRY_SECONDS."""
    no_snap = Config(home=tmp_path / "no-snap", port=1)
    no_snap.export_dir.mkdir(parents=True)
    assert exports_began(no_snap, hours=30) == [2, 24 * 60 + 3]

    for index, (hours_ago, minute) in enumerate(((25, 2), (23, 60), (-72, 24 * 60 + 1))):
        case_cfg = Config(home=tmp_path / f"age-{index}", port=1)
        snapshot_taken(case_cfg, STARTED - timedelta(hours=hours_ago))
        assert exports_began(case_cfg, hours=25)[0] == minute

    sleep_cfg = Config(home=tmp_path / "sleep", port=1)
    snapshot_taken(sleep_cfg, STARTED)
    assert exports_began(sleep_cfg, hours=32, sleeps={1: 30}) == [31 * 60]

    retry_cfg = Config(home=tmp_path / "retry", port=1)
    retry_cfg.export_dir.mkdir(parents=True)
    assert db.EXPORT_RETRY_SECONDS == 600
    assert exports_began(retry_cfg, hours=2, failures=1) == [2, 13]


def test_snapshot_timestamp_parsing_and_wall_clock_export(cfg, tmp_path):
    parse_home = tmp_path / "parse-home"
    out = parse_home / "exports"
    assert db.newest_snapshot_at(out) is None
    earlier = snapshot_taken(Config(home=parse_home, port=1), STARTED - timedelta(days=1))
    out = earlier.parent
    (out / f".tmp-{STARTED:%Y%m%dT%H%M%S%fZ}").mkdir()
    (out / "latest").symlink_to(earlier.name)
    # The pattern of a snapshot's name takes a month no calendar has.
    (out / "20261399T000000000000Z").mkdir()
    assert db.newest_snapshot_at(out) == STARTED - timedelta(days=1)
    snapshot_taken(Config(home=parse_home, port=1), STARTED)
    assert db.newest_snapshot_at(out) == STARTED

    wall_cfg = Config(home=tmp_path / "wall-home", port=1)
    snapshot_taken(wall_cfg, datetime.now(UTC) - timedelta(hours=25))
    wall_stop = threading.Event()
    # Stops a server that never exports, so that this test fails and does not hang.
    wall_gave_up = threading.Timer(10, wall_stop.set)
    wall_gave_up.start()
    began: list[float] = []

    class Server(MemoryServer):
        def export(self) -> Path:
            began.append(time.time())
            wall_stop.set()
            return Path("/snapshot")

    Server(wall_cfg).serve_forever(wall_stop, poll_seconds=0.005)
    wall_gave_up.cancel()
    assert len(began) == 1

    server = MemoryServer(cfg)
    server.start()
    exported_paths: list[Path] = []
    try:
        stop = threading.Event()
        # Stops a server that never exports, so that this test fails and does not hang.
        gave_up = threading.Timer(30, stop.set)
        gave_up.start()

        def exported_once(path: Path) -> None:
            exported_paths.append(path)
            stop.set()

        server.serve_forever(stop, on_export=exported_once, poll_seconds=0.005)
        gave_up.cancel()
        assert [p.name for p in exported_paths] == [(cfg.export_dir / "latest").resolve().name]
        taken = db.newest_snapshot_at(cfg.export_dir)
        assert taken is not None
        assert abs(taken.timestamp() - time.time()) < 60

        for hours_later, more in ((0, 0), (23, 1)):
            stop = threading.Event()
            clock = WallClock(stop, hours=2, start=time.time() + hours_later * 3600)
            server.serve_forever(stop, on_export=exported_paths.append, poll_seconds=0, clock=clock)
            assert len(exported_paths) == 1 + more
    finally:
        server.stop()


def test_serve_forever_refreshes_message_fts_and_recovers_from_fts_errors(cfg, tmp_path):
    # 1. Normal path: serve_forever invokes on_message_fts after eligible messages arrive.
    server = MemoryServer(
        cfg,
        export_interval_hours=0,
        message_fts_poll_seconds=0.01,
        message_fts_min_new_docs=1,
    )
    server.start()
    refreshed: list[MessageFtsRefreshResult] = []
    stop = threading.Event()
    gave_up = threading.Timer(10, stop.set)
    try:
        with MemoryClient.from_config(cfg) as client:
            sid = client.new_ids()[0]
            client.insert(
                [
                    (
                        "sessions",
                        [
                            {
                                "session_id": sid,
                                "agent_id": "oh-my-pi",
                                "capture_completeness": "full",
                                "started_at": datetime.now(UTC),
                            }
                        ],
                    ),
                    (
                        "events",
                        [
                            event(
                                sid,
                                1,
                                kind="user_msg",
                                role="user",
                                content="Distinctive quackftsneedle message content",
                            )
                        ],
                    ),
                ]
            )

        def on_message_fts(result: MessageFtsRefreshResult) -> None:
            refreshed.append(result)
            stop.set()

        gave_up.start()
        server.serve_forever(stop, on_message_fts=on_message_fts, poll_seconds=0.005)
        gave_up.cancel()

        assert len(refreshed) == 1
        assert refreshed[0].rebuilt is True
        assert refreshed[0].added_docs >= 1
        assert refreshed[0].doc_count >= 1
        with MemoryClient.from_config(cfg) as client:
            _, rows = client.query(
                "SELECT content FROM message_fts_docs WHERE content LIKE '%quackftsneedle%'"
            )
            assert rows == [("Distinctive quackftsneedle message content",)]
    finally:
        gave_up.cancel()
        server.stop()

    # 2. Failure path: missing derived cache table triggers on_error("message FTS refresh", exc)
    # without taking the server down or leaving server.con in a broken transaction.
    broken_cfg = Config(home=tmp_path / "broken-fts", port=free_port())
    initialize_home(broken_cfg)
    con = open_direct(broken_cfg.db_path)
    try:
        con.execute("DROP TABLE message_fts_docs")
    finally:
        con.close()

    broken_server = MemoryServer(
        broken_cfg,
        export_interval_hours=0,
        message_fts_poll_seconds=0.01,
        message_fts_min_new_docs=1,
    )
    broken_server.start()
    errors: list[tuple[str, Exception]] = []
    stop_broken = threading.Event()
    gave_up_broken = threading.Timer(10, stop_broken.set)
    try:

        def on_error(step: str, exc: Exception) -> None:
            errors.append((step, exc))
            if step == "message FTS refresh":
                stop_broken.set()

        gave_up_broken.start()
        broken_server.serve_forever(stop_broken, on_error=on_error, poll_seconds=0.005)
        gave_up_broken.cancel()

        assert len(errors) == 1
        assert errors[0][0] == "message FTS refresh"
        assert isinstance(errors[0][1], duckdb.CatalogException)
        with MemoryClient.from_config(broken_cfg) as client:
            assert client.query("SELECT 1")[1] == [(1,)]
    finally:
        gave_up_broken.cancel()
        broken_server.stop()
