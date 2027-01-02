"""Helpers shared by the test modules. Fixtures live in conftest.py."""

from __future__ import annotations

import contextlib
import io
import json
import signal
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb

from agent_memory import db
from agent_memory.capture.record import Record
from agent_memory.config import Config


def new_id() -> str:
    return str(uuid.uuid4())


def scalar(con: duckdb.DuckDBPyConnection, sql: str, params: Sequence[Any] = ()) -> Any:
    row = con.execute(sql, list(params)).fetchone()
    if row is None:
        raise AssertionError(f"no rows from: {sql}")
    return row[0]


def insert_rows(
    con: duckdb.DuckDBPyConnection, rows_by_table: Mapping[str, Sequence[Mapping[str, Any]]]
) -> None:
    for table, rows in rows_by_table.items():
        types = dict(
            con.execute(
                "SELECT column_name, data_type FROM duckdb_columns() "
                "WHERE database_name = current_database() AND schema_name = 'main' "
                "AND table_name = ?",
                [table],
            ).fetchall()
        )
        for row in rows:
            cols = list(row)
            collist = ", ".join(f'"{c}"' for c in cols)
            placeholders = ", ".join(
                "?::JSON::VARIANT" if types[c] == "VARIANT" else "?" for c in cols
            )
            values = [
                json.dumps(row[c]) if types[c] == "VARIANT" and row[c] is not None else row[c]
                for c in cols
            ]
            con.execute(f"INSERT INTO {table} ({collist}) VALUES ({placeholders})", values)


@dataclass(frozen=True)
class Chain:
    session_id: str
    user_event: str
    recall_event: str
    answer_event: str
    end_event: str
    memory_id: str
    retrieval_id: str
    now: datetime


class Terminal(io.StringIO):
    """Standard input while a human types at a terminal."""

    def isatty(self) -> bool:
        return True


def by_key(records: Sequence[Record]) -> dict[tuple[str, str], Record]:
    return {(r.kind, r.source_key): r for r in records}


def keys_of(records: Sequence[Record]) -> list[tuple[str, str]]:
    return [(r.kind, r.source_key) for r in records]


def write_jsonl(path: Path, entries: Sequence[Mapping[str, Any] | str]) -> Path:
    lines = [e if isinstance(e, str) else json.dumps(e) for e in entries]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def seed_migrations_through(con: duckdb.DuckDBPyConnection, max_version: int) -> list[db.Migration]:
    """Initialize a database with real migrations up through max_version without patching db."""
    subset = [m for m in db.available_migrations() if m.version <= max_version]
    return db.migrate(con, migrations=subset)


class RecordingClient(db.MemoryClient):
    """MemoryClient that records (sql, row_count) for every query() call."""

    def __init__(self, uri: str, token: str, *, log: list[tuple[str, int]]) -> None:
        super().__init__(uri, token)
        self._log = log

    @classmethod
    def recording(cls, log: list[tuple[str, int]]) -> Callable[[Config], RecordingClient]:
        return lambda cfg: cls(cfg.uri, cfg.read_token(), log=log)

    def query(self, sql: str) -> tuple[list[str], list[tuple]]:
        cols, rows = super().query(sql)
        self._log.append((sql, len(rows)))
        return cols, rows


class QueuedIdClient(db.MemoryClient):
    """MemoryClient that yields queued UUIDs before falling back to DuckDB uuidv7()."""

    def __init__(self, uri: str, token: str, *, queue: deque[str]) -> None:
        super().__init__(uri, token)
        self._queue = queue

    @classmethod
    def with_queue(cls, queue: deque[str]) -> Callable[[Config], QueuedIdClient]:
        return lambda cfg: cls(cfg.uri, cfg.read_token(), queue=queue)

    def new_ids(self, n: int = 1) -> list[str]:
        out: list[str] = []
        while len(out) < n and self._queue:
            out.append(self._queue.popleft())
        if len(out) < n:
            out.extend(super().new_ids(n - len(out)))
        return out


def run_serve_until_sigterm(
    cfg: Config,
    args: Sequence[str] = (),
    *,
    ready: Callable[[], bool] | None = None,
    timeout: float = 15.0,
) -> tuple[int, str, str]:
    """Run ``mem serve`` in-process on the main thread and stop it with a real SIGTERM."""
    from agent_memory.cli import main

    def _server_listening() -> bool:
        try:
            with db.MemoryClient.from_config(cfg) as client:
                client.query("SELECT 1")
            return True
        except Exception:
            return False

    predicate = ready or _server_listening
    done = threading.Event()
    timed_out = threading.Event()

    def _stopper() -> None:
        deadline = time.monotonic() + timeout
        while not done.is_set():
            if predicate():
                if not done.is_set():
                    signal.raise_signal(signal.SIGTERM)
                return
            if time.monotonic() >= deadline:
                timed_out.set()
                if not done.is_set():
                    signal.raise_signal(signal.SIGTERM)
                return
            time.sleep(0.02)

    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)
    out, err = io.StringIO(), io.StringIO()
    watcher = threading.Thread(target=_stopper, daemon=True)
    watcher.start()
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(["--home", str(cfg.home), "--port", str(cfg.port), "serve", *args])
    finally:
        done.set()
        watcher.join(timeout=2.0)
        signal.signal(signal.SIGINT, prev_sigint)
        signal.signal(signal.SIGTERM, prev_sigterm)

    if timed_out.is_set():
        raise AssertionError(
            f"mem serve did not satisfy ready condition within {timeout}s\n"
            f"stdout={out.getvalue()!r}\nstderr={err.getvalue()!r}"
        )
    return code, out.getvalue(), err.getvalue()
