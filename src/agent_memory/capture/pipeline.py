"""Deliver records to the ledger, or to the spool when the server is unreachable; replay later."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..config import Config, ConfigError
from ..db import MemoryClient
from .observations import last_import_end, last_import_waiting
from .record import Record, RecordError, now, parse_ts
from .redact import Redactor, redactor_for
from .spool import DONE_KEEP_DAYS, Spool, SpoolFile
from .writer import Rejection, Writer, WriteResult

if TYPE_CHECKING:
    import duckdb

    from ..adapters.base import Adapter

# How long a hook waits for the ledger before it spools what it has.
DEFAULT_DEADLINE = 2.0
# How long the write of a transcript may take. The first import of a long session takes
# seconds, and giving up on it would put the whole transcript in the spool.
IMPORT_DEADLINE = 300.0
# Coarse filesystem mtimes and concurrent hook commits can place a newly appended line
# slightly before `capture_observations.recorded_at`; inside this window we fall back to
# counting non-empty lines against `range_end`.
_MTIME_SKEW_SECONDS = 2.0

_DROID_TRANSCRIPTS_SQL = """
WITH droid_sessions AS (
    SELECT
        session_id,
        harness_session_id,
        metadata.transcript_path::VARCHAR AS row_transcript_path
    FROM sessions
    WHERE agent_id = 'factory-droid'
      AND harness_session_id IS NOT NULL
),
paths AS (
    SELECT
        o.session_id,
        arg_max(
            o.session_metadata.metadata.transcript_path::VARCHAR,
            (o.recorded_at, o.observation_id)
        ) AS transcript_path
    FROM capture_observations o
    JOIN droid_sessions d ON d.session_id = o.session_id
    WHERE o.session_metadata.metadata.transcript_path::VARCHAR IS NOT NULL
    GROUP BY o.session_id
),
imports AS (
    SELECT
        o.session_id,
        arg_max(o.cursor_end, (o.recorded_at, o.range_end)) AS cursor_end,
        arg_max(o.range_end, (o.recorded_at, o.range_end)) AS range_end,
        max(o.recorded_at) AS last_imported_at
    FROM capture_observations o
    JOIN droid_sessions d ON d.session_id = o.session_id
    WHERE o.source_mode = 'transcript_import'
      AND o.cursor_end IS NOT NULL
      AND o.range_end IS NOT NULL
    GROUP BY o.session_id
)
SELECT
    d.session_id::VARCHAR,
    d.harness_session_id,
    coalesce(p.transcript_path, d.row_transcript_path) AS transcript_path,
    i.cursor_end,
    i.range_end,
    i.last_imported_at
FROM droid_sessions d
LEFT JOIN paths p ON p.session_id = d.session_id
LEFT JOIN imports i ON i.session_id = d.session_id
WHERE coalesce(p.transcript_path, d.row_transcript_path) IS NOT NULL
"""


def deadline_from_env() -> float:
    raw = os.environ.get("AGENT_MEMORY_DEADLINE")
    try:
        return float(raw) if raw else DEFAULT_DEADLINE
    except ValueError:
        return DEFAULT_DEADLINE


@dataclass
class Delivery:
    """Where the records handed to `deliver` went. Each one is in the ledger, in the spool,
    or, when the ledger rejected it, in a file under spool/failed/."""

    written: WriteResult | None = None  # None when the ledger was not reached
    spooled: list[Path] = field(default_factory=list)
    failed_paths: list[Path] = field(default_factory=list)
    error: str | None = None  # why records went to the spool


def make_redactor(cfg: Config) -> Redactor:
    try:
        token = cfg.read_token()
    except ConfigError:
        token = None
    return redactor_for(token)


@dataclass
class _Attempt:
    """What the writing thread got done before the deadline."""

    written: WriteResult | None = None
    unreported: list[Record] = field(default_factory=list)


def _with_ledger(
    cfg: Config,
    work: Callable[[MemoryClient], None],
    deadline: float,
    *,
    client_factory: Callable[[Config], MemoryClient] = MemoryClient.from_config,
) -> str | None:
    """Do `work` on a connection to the ledger. Returns why it failed, or that it had not
    finished by the deadline, in which case it may still be going on."""
    failures: list[str] = []

    def run() -> None:
        try:
            with client_factory(cfg) as client:
                work(client)
        except Exception as exc:
            failures.append(f"{type(exc).__name__}: {exc}")

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(deadline)
    if failures:
        return failures[0]
    return "timed out waiting for the server" if worker.is_alive() else None


def deliver(
    cfg: Config,
    records: Sequence[Record],
    *,
    spool_only: bool = False,
    deadline: float | None = None,
    client_factory: Callable[[Config], MemoryClient] = MemoryClient.from_config,
) -> Delivery:
    """Write records now if the server answers within the deadline, else append to the spool.

    Nothing handed over is dropped. A record the ledger rejects is kept under spool/failed/
    and noted in the ledger as a capture error, while the rest of the batch is written.
    Spooled records are redacted again at replay, so the spool holds redacted text too.
    Raises only when the records could not be kept anywhere.
    """
    if not records:
        return Delivery(written=WriteResult())
    spool = Spool(cfg.spool_dir)
    redactor = make_redactor(cfg)
    error = None
    if not spool_only:
        attempt = _Attempt()

        def write(client: MemoryClient) -> None:
            writer = Writer(client, cfg.blob_dir, redactor)
            written = writer.write(records)
            attempt.unreported = [
                capture_error(r.record, r.record.to_json(), r.reason) for r in written.rejected
            ]
            attempt.written = written
            if attempt.unreported:
                writer.write(attempt.unreported)
                attempt.unreported = []

        failure = _with_ledger(
            cfg,
            write,
            deadline if deadline is not None else deadline_from_env(),
            client_factory=client_factory,
        )
        error = redactor.text(failure)[0] if failure else None
        if attempt.written is not None:
            return Delivery(
                written=attempt.written,
                # A capture error the ledger did not take in time is replayed like any record.
                spooled=spool.append(redactor.record(rec) for rec in attempt.unreported),
                failed_paths=_keep_rejected(spool, attempt.written.rejected),
                error=error,
            )
        error = error or "server unavailable"
    paths = spool.append(redactor.record(rec) for rec in records)
    return Delivery(spooled=paths, error=error)


def catch_up(
    cfg: Config,
    adapter: Adapter,
    harness_session_id: str,
    transcript: Path,
    *,
    spool_only: bool = False,
) -> Delivery:
    """Bring the ledger up to date with a session's transcript, reading on from where the
    last import of it ended.

    The ledger says where that was. When it does not answer within the deadline a hook
    allows, the import of the session that waits in the spool says it, and what is read
    goes to the spool. With no import to go on from, the whole transcript is read.
    Raises what the adapter raises for a file it cannot read, and otherwise as `deliver`.
    """
    agent_id = adapter.agent_id
    ends: list[tuple[str, int] | None] = []
    error = None
    if not spool_only:
        failure = _with_ledger(
            cfg,
            lambda client: ends.append(last_import_end(client, agent_id, harness_session_id)),
            deadline_from_env(),
        )
        error = make_redactor(cfg).text(failure)[0] if failure else None
    to_spool = spool_only or error is not None
    end = (
        last_import_waiting(Spool(cfg.spool_dir).waiting(agent_id, harness_session_id))
        if to_spool
        else ends[0]
    )
    records = (
        adapter.from_transcript(transcript, since_key=end[0], since_line=end[1])
        if end
        else adapter.from_transcript(transcript)
    )
    if to_spool:
        delivery = deliver(cfg, records, spool_only=True)
        delivery.error = error
        return delivery
    return deliver(cfg, records, deadline=IMPORT_DEADLINE)


@dataclass(frozen=True)
class TranscriptCandidate:
    """A recorded Droid session with a transcript path on disk and its latest import."""

    session_id: str
    harness_session_id: str
    transcript_path: Path
    cursor_end: str | None
    range_end: int | None
    last_imported_at: datetime | None


@dataclass
class CatchUpResult:
    """Outcome of a fallback pass importing unread Droid transcript tails."""

    checked: int = 0
    imported: int = 0
    events: int = 0
    skipped: int = 0
    failed_records: int = 0
    failed_paths: list[Path] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def _last_nonempty_line(path: Path) -> int:
    last = 0
    with path.open("rb") as fh:
        for number, line in enumerate(fh, start=1):
            if line.strip():
                last = number
    return last


def _candidates_from_rows(rows: Sequence[tuple[Any, ...]]) -> list[TranscriptCandidate]:
    out: list[TranscriptCandidate] = []
    for session_id, hsid, raw_path, cursor_end, range_end, last_imported_at in rows:
        if not raw_path or not hsid:
            continue
        out.append(
            TranscriptCandidate(
                session_id=str(session_id),
                harness_session_id=str(hsid),
                transcript_path=Path(str(raw_path)).expanduser(),
                cursor_end=str(cursor_end) if cursor_end is not None else None,
                range_end=int(range_end) if range_end is not None else None,
                last_imported_at=parse_ts(last_imported_at)
                if last_imported_at is not None
                else None,
            )
        )
    return out


def _due_candidates(
    candidates: Sequence[TranscriptCandidate],
    *,
    now_ts: float,
    settle_seconds: float,
    seen_stats: dict[tuple[str, str], tuple[int, int]] | None,
) -> list[tuple[TranscriptCandidate, tuple[int, int]]]:
    due: list[tuple[TranscriptCandidate, tuple[int, int]]] = []
    for candidate in candidates:
        path = candidate.transcript_path
        if path.suffix != ".jsonl":
            continue
        try:
            st = path.stat()
        except OSError:
            continue
        if not stat.S_ISREG(st.st_mode) or st.st_size == 0:
            continue
        key = (candidate.session_id, str(path))
        sig = (st.st_mtime_ns, st.st_size)
        if seen_stats is not None and seen_stats.get(key) == sig:
            continue
        if settle_seconds > 0 and now_ts - st.st_mtime < settle_seconds:
            # Avoid racing an active hook or a half-flushed line; retry on the next pass.
            continue
        if candidate.last_imported_at is None:
            due.append((candidate, sig))
            continue
        last_ts = candidate.last_imported_at.timestamp()
        if st.st_mtime > last_ts:
            due.append((candidate, sig))
            continue
        if st.st_mtime >= last_ts - _MTIME_SKEW_SECONDS:
            try:
                last_line = _last_nonempty_line(path)
            except OSError:
                continue
            if last_line > (candidate.range_end or 0):
                due.append((candidate, sig))
                continue
        if seen_stats is not None:
            seen_stats[key] = sig
    return due


def _import_due_transcripts(
    cfg: Config,
    client: MemoryClient,
    due: Sequence[tuple[TranscriptCandidate, tuple[int, int]]],
    *,
    seen_stats: dict[tuple[str, str], tuple[int, int]] | None,
    stop: threading.Event | None,
    result: CatchUpResult,
) -> None:
    from ..adapters.base import UnsupportedTranscript
    from ..adapters.droid import DroidAdapter

    adapter = DroidAdapter()
    redactor = make_redactor(cfg)
    writer = Writer(client, cfg.blob_dir, redactor)
    spool = Spool(cfg.spool_dir)

    for candidate, sig in due:
        if stop is not None and stop.is_set():
            break
        path = candidate.transcript_path
        key = (candidate.session_id, str(path))
        try:
            end = last_import_end(client, adapter.agent_id, candidate.harness_session_id)
            records = (
                adapter.from_transcript(path, since_key=end[0], since_line=end[1])
                if end
                else adapter.from_transcript(path)
            )
            if records:
                written = writer.write(records)
                if written.rejected:
                    unreported = [
                        capture_error(r.record, r.record.to_json(), r.reason)
                        for r in written.rejected
                    ]
                    writer.write(unreported)
                    result.failed_records += len(written.rejected)
                    result.failed_paths.extend(_keep_rejected(spool, written.rejected))
                result.imported += 1
                result.events += written.events
                result.skipped += written.skipped
            if seen_stats is not None:
                try:
                    after = path.stat()
                except OSError:
                    after = None
                if after is not None and (after.st_mtime_ns, after.st_size) == sig:
                    seen_stats[key] = sig
        except (UnsupportedTranscript, UnicodeDecodeError) as exc:
            msg = redactor.text(f"{path.name}: {type(exc).__name__}: {exc}")[0]
            result.errors.append(msg)
            if seen_stats is not None:
                seen_stats[key] = sig
        except Exception as exc:
            msg = redactor.text(f"{path.name}: {type(exc).__name__}: {exc}")[0]
            result.errors.append(msg)


def catch_up_transcripts(
    cfg: Config,
    *,
    con: duckdb.DuckDBPyConnection | None = None,
    settle_seconds: float = 0.0,
    seen_stats: dict[tuple[str, str], tuple[int, int]] | None = None,
    now_ts: float | None = None,
    stop: threading.Event | None = None,
) -> CatchUpResult:
    """Import unread tails of recorded Droid transcripts that are newer than their last import.

    Used as a fallback when Droid's `SessionEnd` hook fails on terminal exit, leaving the
    last turn's outcome and any trailing entries unread on disk. Reads only transcripts
    already named by a captured Droid session; does not fabricate `session_end` events.

    When `con` is given (the server's own connection), discovery reads it directly and opens
    a Quack client only when at least one transcript is due. Otherwise discovery and writes
    share one client connection.
    """
    check_now = time.time() if now_ts is None else now_ts
    result = CatchUpResult()
    if con is not None:
        rows = con.execute(_DROID_TRANSCRIPTS_SQL).fetchall()
        candidates = _candidates_from_rows(rows)
        result.checked = len(candidates)
        due = _due_candidates(
            candidates, now_ts=check_now, settle_seconds=settle_seconds, seen_stats=seen_stats
        )
        if not due:
            return result
        with MemoryClient.from_config(cfg) as client:
            _import_due_transcripts(
                cfg, client, due, seen_stats=seen_stats, stop=stop, result=result
            )
        return result
    with MemoryClient.from_config(cfg) as client:
        _, rows = client.query(_DROID_TRANSCRIPTS_SQL)
        candidates = _candidates_from_rows(rows)
        result.checked = len(candidates)
        due = _due_candidates(
            candidates, now_ts=check_now, settle_seconds=settle_seconds, seen_stats=seen_stats
        )
        if not due:
            return result
        _import_due_transcripts(cfg, client, due, seen_stats=seen_stats, stop=stop, result=result)
    return result


def _keep_rejected(spool: Spool, rejected: Sequence[Rejection]) -> list[Path]:
    lines: dict[tuple[str, str], list[str]] = {}
    for rejection in rejected:
        rec = rejection.record
        lines.setdefault((rec.agent_id, rec.harness_session_id), []).append(rec.to_json())
    return [path for key, kept in lines.items() if (path := spool.write_failed(*key, kept))]


@dataclass
class ReplayResult:
    files: int = 0
    inserted: int = 0
    skipped: int = 0
    failed_lines: int = 0
    purged: int = 0
    failed_paths: list[Path] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def replay_spool(
    cfg: Config,
    *,
    purge_done_days: float = DONE_KEEP_DAYS,
    client_factory: Callable[[Config], MemoryClient] = MemoryClient.from_config,
) -> ReplayResult:
    """Replay every pending spool file in order. A line that cannot be read, or a record the
    ledger rejects, becomes a capture_error event and is kept under spool/failed/; the rest
    still lands. When the ledger is unavailable this raises and the files stay pending.

    Then delete the files replayed more than `purge_done_days` ago. Only a replay adds to
    spool/done/, so one that also takes from it is all that keeps the directory bounded."""
    spool = Spool(cfg.spool_dir)
    result = ReplayResult()
    with spool.replay_lock() as acquired:
        if not acquired:
            return result
        pending = spool.pending()
        if pending:
            redactor = make_redactor(cfg)
            with client_factory(cfg) as client:
                writer = Writer(client, cfg.blob_dir, redactor)
                _replay_files(spool, writer, [spool.claim(file) for file in pending], result)
        result.purged = len(spool.purge_done(purge_done_days))
    return result


def _replay_files(
    spool: Spool, writer: Writer, files: list[SpoolFile], result: ReplayResult
) -> None:
    """Write the claimed snapshot as one batch, so that a record can refer to one in another
    file whatever the files' mtimes."""
    records: list[Record] = []
    origin: list[tuple[SpoolFile, int]] = []
    errors: list[Record] = []
    bad_by_file: dict[Path, list[str]] = {file.path: [] for file in files}

    def fail(
        file: SpoolFile, number: int, line: str, reason: str, session: Record | SpoolFile
    ) -> None:
        bad_by_file[file.path].append(line)
        errors.append(capture_error(session, line, reason, file=file.path.name, line=number))
        result.errors.append(f"{file.path.name} line {number}: {reason}")

    for file in files:
        sanitized: list[str] = []
        for number, line in spool.lines(file.path):
            try:
                record = writer.redactor.record(Record.from_json(line))
            except RecordError as exc:
                line = kept_of_line(writer.redactor, line)
                sanitized.append(line)
                fail(file, number, line, writer.redactor.text(str(exc))[0], file)
                continue
            records.append(record)
            origin.append((file, number))
            sanitized.append(record.to_json())
        spool.rewrite(file, sanitized)
    written = writer.write(records)
    for rejection in written.rejected:
        file, number = origin[rejection.index]
        fail(file, number, rejection.record.to_json(), rejection.reason, rejection.record)
    result.errors.extend(written.warnings)
    if errors:
        reported = writer.write(errors)
        written.add(reported)
        result.errors.extend(f"capture error not recorded: {r.reason}" for r in reported.rejected)
    result.files += len(files)
    result.inserted += written.inserted
    result.skipped += written.skipped
    for file in files:
        bad = bad_by_file[file.path]
        result.failed_lines += len(bad)
        kept = spool.write_failed(file.agent_id, file.harness_session_id, bad)
        if kept and kept not in result.failed_paths:
            result.failed_paths.append(kept)
        spool.mark_done(file)


def kept_of_line(redactor: Redactor, line: str) -> str:
    """What is kept of a line that is not a capture record: its JSON, redacted, or only its
    hash when it is not JSON, since text that cannot be read cannot be redacted by field."""
    try:
        unread = json.loads(line)
    except json.JSONDecodeError:
        unread = {"unparseable_line_sha256": hashlib.sha256(line.encode()).hexdigest()}
    return json.dumps(redactor.value(unread)[0], ensure_ascii=False)


def capture_error(session: Record | SpoolFile, raw: str, reason: str, **source: Any) -> Record:
    """The note the ledger keeps about text it did not take, in the session the text belongs
    to. It is keyed by that text, so failing on the same text again adds nothing."""
    return Record(
        agent_id=session.agent_id,
        harness_session_id=session.harness_session_id,
        kind="capture_error",
        ts=now(),
        source_key=hashlib.sha256(raw.encode()).hexdigest(),
        content=reason[:4096],
        payload={**source, "raw": raw[:4096]},
    )
