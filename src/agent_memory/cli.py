"""The `mem` command."""

import contextlib
import json
import os
import signal
import sys
import threading
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Any

import duckdb
import typer

from . import __version__, audit
from .adapters import HARNESS_NAMES, UnsupportedTranscript, get_adapter
from .adapters.base import Adapter
from .admission.cli import admit_app
from .capture.pipeline import (
    IMPORT_DEADLINE,
    CatchUpResult,
    Delivery,
    catch_up,
    catch_up_transcripts,
    deliver,
    replay_spool,
)
from .capture.spool import DONE_KEEP_DAYS, Spool
from .capture.stream import RecordStream
from .config import Config, ConfigError, RootOptions, command_config
from .db import (
    EXPORT_KEEP,
    MEMORY_LIMIT,
    MESSAGE_FTS_POLL_SECONDS,
    TRANSCRIPT_POLL_SECONDS,
    AgentMemoryError,
    MemoryClient,
    MemoryServer,
    applied_migrations,
    available_migrations,
    export_snapshot,
    initialize_home,
    migrate,
    open_direct,
)
from .extension import extension_app
from .graph.cli import graph_app
from .hooks import hooks_app, runs_hook
from .judge.cli import judge_app
from .log_rotation import DEFAULT_LOG_BACKUP_COUNT, DEFAULT_LOG_MAX_BYTES
from .mcp_server.tools import ToolError
from .recheck import register as register_recheck
from .review import review_app
from .service import service_app
from .usefulness.cli import usefulness_app

app = typer.Typer(
    name="mem",
    help="Shared, auditable memory for AI coding agents.",
    no_args_is_help=True,
    add_completion=False,
    # Local variables in a traceback can include the server token.
    pretty_exceptions_show_locals=False,
)


def _show_version(value: bool) -> None:
    if value:
        print(f"nucifraga {__version__}")
        raise typer.Exit()


@app.callback()
def _root(
    ctx: typer.Context,
    home: Annotated[
        Path | None,
        typer.Option(
            help="Data directory. Defaults to $AGENT_MEMORY_HOME, then ~/.agent-memory.",
            show_default=False,
        ),
    ] = None,
    port: Annotated[
        int | None,
        typer.Option(
            help="Quack port. Defaults to $AGENT_MEMORY_PORT, then 9494.", show_default=False
        ),
    ] = None,
    version: Annotated[
        bool,
        typer.Option(
            "--version", callback=_show_version, is_eager=True, help="Show the version and exit."
        ),
    ] = False,
) -> None:
    ctx.obj = RootOptions(home=home, port=port)


@app.command()
def init(ctx: typer.Context) -> None:
    """Create the data directory, token, and database. Safe to re-run."""
    cfg = command_config(ctx)
    result = initialize_home(cfg)
    print(f"home      {cfg.home}")
    print(f"database  {cfg.db_path}")
    print(f"token     {cfg.token_path} ({'created' if result.created_token else 'kept existing'})")
    applied = ", ".join(m.label for m in result.applied) or "none (up to date)"
    print(f"migrated  {applied}")
    print("\nNext: mem serve   (then, in another shell: mem smoke --live)")


@app.command("migrate")
def migrate_command(
    ctx: typer.Context,
    status: Annotated[
        bool, typer.Option("--status", help="Show migration status without applying.")
    ] = False,
) -> None:
    """Apply pending migrations. The server must be stopped."""
    cfg = command_config(ctx)
    con = open_direct(cfg.db_path, read_only=status)
    try:
        if status:
            applied = applied_migrations(con)
            for m in available_migrations():
                state = "applied" if m.version in applied else "pending"
                if m.version in applied and applied[m.version] != m.checksum:
                    state = "CHANGED SINCE APPLIED"
                print(f"{m.label:<30} {state}")
            return
        done = migrate(con)
    finally:
        con.close()
    print("applied: " + (", ".join(m.label for m in done) or "nothing to do"))


def run_server(
    server: MemoryServer,
    *,
    stop: threading.Event | None = None,
    install_signals: bool = True,
    poll_seconds: float = 1.0,
) -> None:
    """Start `server`, drain spooled records, and serve until `stop` is set."""
    stop = stop or threading.Event()
    if install_signals:
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_: stop.set())
    server.start()
    print(f"serving {server.cfg.db_path} on {server.cfg.uri}", flush=True)
    if server.removed_temporary_bytes:
        print(
            f"temporary files removed: {server.removed_temporary_bytes / 1e6:.1f} MB "
            "left by an earlier server",
            flush=True,
        )
    try:
        _drain_spool(server.cfg)
        server.serve_forever(
            stop,
            on_export=lambda path: print(f"exported {path}", flush=True),
            on_catch_up=_report_catch_up,
            on_error=lambda step, exc: print(f"{step} failed: {exc}", file=sys.stderr, flush=True),
            poll_seconds=poll_seconds,
        )
    finally:
        server.stop()
        print("stopped", flush=True)


@app.command()
def serve(
    ctx: typer.Context,
    export_interval_hours: Annotated[
        float,
        typer.Option(
            min=0, help="Write a Parquet snapshot when the newest is this old; 0 disables."
        ),
    ] = 24.0,
    export_keep: Annotated[
        int, typer.Option(min=0, help="Snapshots to keep; older ones are deleted. 0 keeps all.")
    ] = EXPORT_KEEP,
    memory_limit: Annotated[
        str,
        typer.Option(
            help="The most memory the database may hold: a size such as 2GB, "
            "or a share of the machine's such as 10%."
        ),
    ] = MEMORY_LIMIT,
    transcript_poll_seconds: Annotated[
        float,
        typer.Option(
            min=0,
            help="Check recorded Droid transcripts for unread tails every this many seconds; "
            "0 disables.",
        ),
    ] = TRANSCRIPT_POLL_SECONDS,
    message_fts_poll_seconds: Annotated[
        float,
        typer.Option(
            min=0,
            help="Refresh the derived message FTS cache every this many seconds; 0 disables.",
        ),
    ] = MESSAGE_FTS_POLL_SECONDS,
    log_file: Annotated[
        Path | None,
        typer.Option(
            help="Write stdout and stderr to a size-bounded rotating log file instead of the "
            "terminal.",
            show_default=False,
        ),
    ] = None,
    log_max_bytes: Annotated[
        int,
        typer.Option(
            min=0,
            help="With --log-file, rotate after this many bytes; 0 disables rotation.",
        ),
    ] = DEFAULT_LOG_MAX_BYTES,
    log_backups: Annotated[
        int,
        typer.Option(
            min=0,
            help="With --log-file, rotated backup files to keep (<log>.1 .. <log>.N).",
        ),
    ] = DEFAULT_LOG_BACKUP_COUNT,
) -> None:
    """Serve the database to local clients over Quack until interrupted."""
    with contextlib.ExitStack() as stack:
        if log_file is not None:
            from .log_rotation import RotatingLogStream

            stream = stack.enter_context(
                RotatingLogStream(log_file, max_bytes=log_max_bytes, backup_count=log_backups)
            )
            stack.enter_context(contextlib.redirect_stdout(stream))
            stack.enter_context(contextlib.redirect_stderr(stream))
        try:
            cfg = command_config(ctx)
            server = MemoryServer(
                cfg,
                export_interval_hours=export_interval_hours,
                export_keep=export_keep,
                memory_limit=memory_limit,
                transcript_poll_seconds=transcript_poll_seconds,
                message_fts_poll_seconds=message_fts_poll_seconds,
            )
            run_server(server)
        except (AgentMemoryError, ConfigError, duckdb.Error) as exc:
            if log_file is None:
                raise
            print(f"mem: {exc}", file=sys.stderr, flush=True)
            raise typer.Exit(1) from None
        except Exception:
            if log_file is None:
                raise
            import traceback

            traceback.print_exc()
            raise typer.Exit(1) from None


@app.command()
def sql(
    ctx: typer.Context,
    query: Annotated[str, typer.Argument(help="SQL to run, or - to read it from stdin.")],
    direct: Annotated[
        bool,
        typer.Option(
            "--direct", help="Open the database file instead of using the server (must be stopped)."
        ),
    ] = False,
    write: Annotated[bool, typer.Option("--write", help="With --direct, open read-write.")] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Print rows as JSON.")] = False,
    max_width: Annotated[
        int, typer.Option(min=0, help="Truncate cells to this width; 0 means no limit.")
    ] = 60,
) -> None:
    """Run a query through the server, or directly against the file with --direct."""
    if write and not direct:
        raise typer.BadParameter("only applies with --direct.", param_hint="--write")
    cfg = command_config(ctx)
    text = sys.stdin.read() if query == "-" else query
    if direct:
        con = open_direct(cfg.db_path, read_only=not write)
        try:
            cursor = con.execute(text)
            columns = [d[0] for d in cursor.description] if cursor.description else []
            rows = cursor.fetchall() if columns else []
        finally:
            con.close()
    else:
        with MemoryClient.from_config(cfg) as client:
            columns, rows = client.query(text)
    if as_json:
        records = [dict(zip(columns, row, strict=True)) for row in rows]
        print(json.dumps(records, default=str, ensure_ascii=False, indent=2))
    else:
        print(render_table(columns, rows, max_width))


@app.command()
def export(
    ctx: typer.Context,
    out: Annotated[
        Path | None,
        typer.Option(help="Export directory. Defaults to <home>/export.", show_default=False),
    ] = None,
    direct: Annotated[
        bool,
        typer.Option(
            "--direct", help="Open the database file instead of using the server (must be stopped)."
        ),
    ] = False,
    keep: Annotated[
        int, typer.Option(min=0, help="Delete older snapshots beyond this many. 0 keeps all.")
    ] = 0,
) -> None:
    """Write every table to Parquet and point <out>/latest at the snapshot."""
    cfg = command_config(ctx)
    target = (out or cfg.export_dir).expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)
    if direct:
        con = open_direct(cfg.db_path, read_only=True)
        try:
            path = export_snapshot(con, target, keep=keep)
        finally:
            con.close()
    else:
        with MemoryClient.from_config(cfg) as client:
            path = client.export(target, keep=keep)
    print(f"exported {path}")


@app.command()
def smoke(
    ctx: typer.Context,
    live: Annotated[
        bool,
        typer.Option(
            "--live", help="Check the running server instead of a throwaway one. Read-only."
        ),
    ] = False,
) -> None:
    """End-to-end check of the server, its policy, and the client."""
    from .smoke import run_ephemeral, run_live

    checks = run_live(command_config(ctx)) if live else run_ephemeral()
    width = max(len(c.name) for c in checks)
    for c in checks:
        print(f"{'PASS' if c.ok else 'FAIL'}  {c.name:<{width}}  {c.detail}")
    failed = sum(not c.ok for c in checks)
    print(f"\n{len(checks) - failed}/{len(checks)} checks passed")
    if failed:
        raise typer.Exit(1)


# Capture


HARNESS_HELP = "Which harness produced the input: " + " or ".join(HARNESS_NAMES) + "."
REASONS_SHOWN = 5


def _report_catch_up(result: CatchUpResult) -> None:
    if result.imported:
        print(
            f"transcript catch-up: {result.imported} session(s), {result.events} event(s) "
            f"inserted, {result.skipped} already present",
            flush=True,
        )
    if result.failed_records:
        kept = ", ".join(str(p) for p in result.failed_paths)
        print(
            f"transcript catch-up: {result.failed_records} record(s) rejected, kept in {kept}",
            file=sys.stderr,
            flush=True,
        )
    for error in result.errors:
        print(f"transcript catch-up: {error}", file=sys.stderr, flush=True)


def _drain_spool(cfg: Config) -> None:
    """Replay what accumulated while the server was down, and delete the files replayed long
    ago. Never fatal for the server."""
    try:
        result = replay_spool(cfg)
    except Exception as exc:
        print(f"spool replay failed: {exc}", file=sys.stderr, flush=True)
        return
    if result.files:
        print(
            f"spool replayed: {result.files} file(s), {result.inserted} rows inserted, "
            f"{result.skipped} already present, {result.failed_lines} line(s) failed",
            flush=True,
        )
    if result.purged:
        print(
            f"spool purged: {result.purged} replayed file(s) older than {DONE_KEEP_DAYS:g} days",
            flush=True,
        )


def _report_delivery(delivery: Delivery, what: str, *, summary: bool = True) -> None:
    """Say where the records went. Problems go to stderr; `summary` adds the outcome on
    stdout, which a harness would pass on to the agent if the command ran as a hook."""
    w = delivery.written
    if w is not None:
        if summary:
            print(
                f"{what}: {w.sessions} session(s), {w.events} event(s), {w.memories} memory(ies), "
                f"{w.actions} action(s) inserted; {w.skipped} already present"
            )
        if w.unresolved_parents:
            print(f"  {len(w.unresolved_parents)} result(s) without a known call", file=sys.stderr)
        if w.rejected:
            kept = ", ".join(str(p) for p in delivery.failed_paths)
            print(f"{what}: {len(w.rejected)} record(s) rejected, kept in {kept}", file=sys.stderr)
            reasons = list(dict.fromkeys(r.reason for r in w.rejected))
            for reason in reasons[:REASONS_SHOWN]:
                print(f"  {reason}", file=sys.stderr)
            if len(reasons) > REASONS_SHOWN:
                print(f"  and {len(reasons) - REASONS_SHOWN} more reason(s)", file=sys.stderr)
        for warning in w.warnings:
            print(f"  {warning}", file=sys.stderr)
    if delivery.spooled:
        reason = f" ({delivery.error})" if delivery.error else ""
        print(
            f"{what}: spooled to {', '.join(str(p) for p in delivery.spooled)}{reason}",
            file=sys.stdout if summary else sys.stderr,
        )


def _hook_failure(message: str) -> typer.Exit:
    """`mem event` runs as a harness hook, where exit code 2 blocks the agent and stdout is
    added to its context. A failure is one line on stderr and exit code 1."""
    print(f"mem event: {message}", file=sys.stderr)
    return typer.Exit(1)


def deliver_hook_event(
    cfg: Config,
    payload: dict[str, Any],
    adapter: Adapter,
    *,
    spool_only: bool = False,
    keep_raw: bool = False,
) -> None:
    """Translate one hook payload through `adapter` and deliver it (plus any due transcript)."""
    try:
        records = adapter.from_hook(payload)
    except ValueError as exc:
        raise _hook_failure(str(exc)) from None
    if keep_raw:
        records = [replace(r, raw=payload) for r in records]
    reached = not spool_only
    if records:
        try:
            delivery = deliver(cfg, records, spool_only=spool_only)
        except Exception as exc:
            raise _hook_failure(f"nothing could be kept: {type(exc).__name__}: {exc}") from None
        _report_delivery(delivery, str(payload.get("hook_event_name")), summary=False)
        reached = delivery.written is not None
    transcript = adapter.transcript_due(payload)
    if transcript is None:
        return
    try:
        # A ledger that did not take the hook's own record is not asked a second time.
        delivery = catch_up(
            cfg, adapter, str(payload["session_id"]), transcript, spool_only=not reached
        )
    except Exception as exc:
        raise _hook_failure(f"transcript not imported: {type(exc).__name__}: {exc}") from None
    _report_delivery(delivery, transcript.name, summary=False)


@app.command()
def event(
    ctx: typer.Context,
    harness: Annotated[str, typer.Option(help=HARNESS_HELP)],
    spool_only: Annotated[
        bool, typer.Option("--spool-only", help="Write to the spool without trying the server.")
    ] = False,
    keep_raw: Annotated[
        bool, typer.Option("--keep-raw", help="Keep the full hook payload under payload.raw.")
    ] = False,
    record_pre_tool: Annotated[
        bool, typer.Option("--record-pre-tool", help="Also record pre-tool hooks as notes.")
    ] = False,
) -> None:
    """Record one hook payload read as JSON from stdin.

    Made to run as a harness hook: it prints nothing on stdout and reports problems on
    stderr. Exits 0 once every record is kept somewhere (the ledger, the spool, or
    spool/failed/ for a record the ledger rejected) and 1 when nothing could be kept. It
    never exits 2, which a harness reads as an instruction to block the agent.

    At a hook where the harness has written to its transcript what no hook carries (for
    Droid, Stop and SessionEnd), it also imports what the transcript has gained since the
    last import of it.
    """
    cfg = command_config(ctx)
    try:
        payload = json.loads(sys.stdin.read())
    except json.JSONDecodeError as exc:
        raise _hook_failure(f"stdin is not JSON: {exc}") from None
    if not isinstance(payload, dict):
        raise _hook_failure("stdin must hold one JSON object")
    try:
        adapter = get_adapter(harness, record_pre_tool=record_pre_tool)
    except ValueError as exc:
        raise _hook_failure(str(exc)) from None
    deliver_hook_event(cfg, payload, adapter, spool_only=spool_only, keep_raw=keep_raw)


@app.command()
def records(
    ctx: typer.Context,
    spool_only: Annotated[
        bool, typer.Option("--spool-only", help="Write to the spool without trying the server.")
    ] = False,
) -> None:
    """Take capture records from stdin, one JSON object per line, until stdin closes.

    Made to be kept running by a harness extension, which writes a line for each record
    and waits for no answer. Records are delivered while stdin is open. Prints nothing on
    stdout and reports problems on stderr. Exits 0 when every line was kept somewhere (the
    ledger, the spool, or spool/failed/) and 1 when one could not be kept anywhere.

    A signal meant for the harness reaches this command too, while the harness still has
    records to hand over. So an interrupt or a hangup is ignored unless stdin is a
    terminal, and the command ends when stdin does. SIGTERM spools what is held and exits.
    """
    cfg = command_config(ctx)

    def report(message: str) -> None:
        # The extension that started this may have stopped reading stderr.
        with contextlib.suppress(OSError):
            print(f"mem records: {message}", file=sys.stderr, flush=True)

    stream = RecordStream(cfg, spool_only=spool_only, report=report)
    stdin = sys.stdin.fileno()
    handlers: dict[int, Any] = {signal.SIGTERM: lambda *_: stream.stop()}
    if not os.isatty(stdin):
        handlers |= {signal.SIGINT: signal.SIG_IGN, signal.SIGHUP: signal.SIG_IGN}
    previous = {number: signal.signal(number, handler) for number, handler in handlers.items()}
    try:
        taken = stream.run(stdin)
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)
    if taken.lost:
        raise typer.Exit(1)


@app.command()
def ingest(
    ctx: typer.Context,
    harness: Annotated[
        str | None, typer.Option(help=HARNESS_HELP + " Required with --transcript.")
    ] = None,
    transcript: Annotated[
        Path | None,
        typer.Option(help="Transcript file to import.", exists=True, dir_okay=False),
    ] = None,
    spool: Annotated[
        bool, typer.Option("--spool", help="Replay pending spool files instead.")
    ] = False,
    catch_up_stale: Annotated[
        bool,
        typer.Option(
            "--catch-up",
            help="Import unread tails of recorded Droid transcripts newer than their last import.",
        ),
    ] = False,
    since_key: Annotated[
        str | None,
        typer.Option(help="Skip transcript entries up to and including this message id."),
    ] = None,
    include_thinking: Annotated[
        bool, typer.Option("--include-thinking", help="Also record assistant thinking blocks.")
    ] = False,
    spool_only: Annotated[
        bool, typer.Option("--spool-only", help="Write to the spool without trying the server.")
    ] = False,
    purge_done: Annotated[
        float,
        typer.Option(help="With --spool, delete replayed files older than this many days."),
    ] = DONE_KEEP_DAYS,
) -> None:
    """Import a transcript, replay the spool, or catch up stale Droid transcripts."""
    cfg = command_config(ctx)
    modes = int(spool) + int(catch_up_stale) + int(transcript is not None)
    if modes != 1:
        raise typer.BadParameter("pass exactly one of --transcript PATH, --spool, or --catch-up")
    if spool:
        result = replay_spool(cfg, purge_done_days=purge_done)
        print(
            f"spool: {result.files} file(s), {result.inserted} rows inserted, "
            f"{result.skipped} already present, {result.failed_lines} line(s) failed"
        )
        for error in result.errors:
            print(f"  {error}", file=sys.stderr)
        for path in result.failed_paths:
            print(f"  failed lines kept in {path}", file=sys.stderr)
        if result.purged:
            print(f"purged {result.purged} replayed file(s)")
        return
    if catch_up_stale:
        caught = catch_up_transcripts(cfg)
        print(
            f"catch-up: {caught.checked} session(s) checked, {caught.imported} imported, "
            f"{caught.events} event(s) inserted, {caught.skipped} already present"
        )
        if caught.failed_records:
            kept = ", ".join(str(p) for p in caught.failed_paths)
            print(f"  {caught.failed_records} record(s) rejected, kept in {kept}", file=sys.stderr)
        for error in caught.errors:
            print(f"  {error}", file=sys.stderr)
        return
    if transcript is None or harness is None:
        raise typer.BadParameter("--transcript needs --harness")
    try:
        adapter = get_adapter(harness)
        records = adapter.from_transcript(
            transcript, since_key=since_key, include_thinking=include_thinking
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from None
    except UnsupportedTranscript as exc:
        raise AgentMemoryError(str(exc)) from None
    if not records:
        print(f"{transcript.name}: nothing new to record")
        return
    delivery = deliver(cfg, records, spool_only=spool_only, deadline=IMPORT_DEADLINE)
    _report_delivery(delivery, transcript.name)


@app.command()
def bridge(
    ctx: typer.Context,
    agent: Annotated[
        str | None,
        typer.Option(
            "--agent",
            help=(
                "Agent id recorded for bridge sessions. Defaults to $AGENT_MEMORY_AGENT, "
                "otherwise oh-my-pi."
            ),
            show_default=False,
        ),
    ] = None,
) -> None:
    """Serve persistent NDJSON stdio memory operations for a harness extension."""
    from .bridge import run_bridge

    cfg = command_config(ctx)
    code = run_bridge(cfg, agent_id=agent)
    if code:
        raise typer.Exit(code)


@app.command()
def context(
    ctx: typer.Context,
    project: Annotated[
        str | None,
        typer.Option(
            help="Project scope. Defaults to $AGENT_MEMORY_PROJECT, then --cwd or cwd basename.",
            show_default=False,
        ),
    ] = None,
    cwd: Annotated[
        str | None,
        typer.Option(
            help="Working directory recorded on the session and used to infer --project.",
            show_default=False,
        ),
    ] = None,
    scope: Annotated[
        list[str] | None,
        typer.Option(
            "--scope",
            help="Scope to read; repeatable. Default: project, detected stack scopes, and global.",
        ),
    ] = None,
    stack: Annotated[
        list[str] | None,
        typer.Option(
            "--stack",
            help=(
                "Stack scope to include (e.g. python or stack:python); repeatable. "
                "Overrides workspace stack detection."
            ),
        ),
    ] = None,
    max_chars: Annotated[
        int,
        typer.Option(
            "--max-chars",
            help="Maximum characters in the rendered block (clamped 200..16000).",
        ),
    ] = 2400,
    max_items: Annotated[
        int,
        typer.Option(
            "--max-items",
            help="Maximum memories in the rendered block (clamped 1..50).",
        ),
    ] = 12,
    agent: Annotated[
        str | None,
        typer.Option(
            "--agent",
            help=(
                "Agent recorded as the actor of this recall. "
                "Defaults to factory-droid with --from-hook, otherwise human."
            ),
            show_default=False,
        ),
    ] = None,
    session: Annotated[
        str | None,
        typer.Option(
            "--session",
            help="Harness session id. Defaults to a timestamped context session.",
            show_default=False,
        ),
    ] = None,
    from_hook: Annotated[
        bool,
        typer.Option(
            "--from-hook",
            help=(
                "Read a Droid SessionStart hook payload on stdin and print context "
                "only on startup or clear."
            ),
        ),
    ] = False,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Print the full JSON session_context result object."),
    ] = False,
) -> None:
    """Print a bounded block of active memories for session start, and record the retrieval."""
    from .bridge import run_context, run_context_hook

    cfg = command_config(ctx)
    if from_hook:
        run_context_hook(
            cfg,
            scopes=scope,
            workspace_stacks=stack,
            max_items=max_items,
            max_chars=max_chars,
            agent_id=agent or "factory-droid",
        )
        return
    run_context(
        cfg,
        project=project,
        cwd=cwd,
        scopes=scope,
        workspace_stacks=stack,
        max_chars=max_chars,
        max_items=max_items,
        agent_id=agent or "human",
        harness_session_id=session,
        as_json=as_json,
    )


audit_app = typer.Typer(help="Read-only ledger diagnostics.", no_args_is_help=True)
app.add_typer(audit_app, name="audit")


@audit_app.command("check")
def audit_check(
    ctx: typer.Context,
    direct: Annotated[
        bool,
        typer.Option(
            "--direct",
            help="Read the stopped database file, including old schemas, without migrating.",
        ),
    ] = False,
    as_json: Annotated[
        bool, typer.Option("--json", help="Print a deterministic report with IDs and reason codes.")
    ] = False,
    strict: Annotated[
        bool, typer.Option("--strict", help="Exit 1 on a warning too, not only on an error.")
    ] = False,
) -> None:
    """Check ledger integrity and provenance without writes.

    Exit 0: no errors; 1: an error, or any finding with --strict; 2: audit could not complete.
    Warnings describe capture coverage and attribution. An unfinished session and one that
    only used the MCP tools always have them, so they are listed without failing the check.
    """
    try:
        cfg = command_config(ctx)
        if direct:
            con = open_direct(cfg.db_path, read_only=True)
            try:
                report = audit.check(con)
            finally:
                con.close()
        else:
            with MemoryClient.from_config(cfg) as client:
                report = audit.check(client)
    except (AgentMemoryError, ConfigError, duckdb.Error, OSError, ValueError, TypeError):
        # Connection errors can embed credentials, paths, or rejected SQL values.
        report = audit.read_failure()
    code = report.exit_code(strict=strict)
    if as_json:
        print(
            json.dumps(report.to_dict(strict=strict), ensure_ascii=False, indent=2, sort_keys=True)
        )
    else:
        counts = report.to_dict()["summary"]
        print(f"audit: {report.status} ({counts['errors']} errors, {counts['warnings']} warnings)")
        for finding in report.findings:
            related = f" related={','.join(finding.related_ids)}" if finding.related_ids else ""
            print(
                f"{finding.severity}: {finding.code} "
                f"{finding.entity_type}={finding.entity_id}{related}"
            )
        if code == 2:
            print(
                "Check configuration, connectivity, and schema. For a stopped old database, "
                "use --direct; this command never initializes or migrates it."
            )
    if code:
        raise typer.Exit(code)


spool_app = typer.Typer(
    help="Inspect the spool of records waiting for the server, and those it rejected."
)
app.add_typer(spool_app, name="spool")
app.add_typer(judge_app, name="judge")
app.add_typer(graph_app, name="graph")
app.add_typer(admit_app, name="admit")
app.add_typer(review_app, name="review")
app.add_typer(hooks_app, name="hooks")
app.add_typer(extension_app, name="extension")
app.add_typer(service_app, name="service")
app.add_typer(usefulness_app, name="usefulness")
register_recheck(app)


@spool_app.command("status")
def spool_status(ctx: typer.Context) -> None:
    """Files and lines per agent: pending replay, or rejected by the ledger."""
    spool = Spool(command_config(ctx).spool_dir)
    rows = [("pending", s) for s in spool.status()] + [("rejected", s) for s in spool.rejected()]
    if not rows:
        print("spool is empty")
        return
    out = [
        (
            s.agent_id,
            state,
            s.files,
            s.lines,
            time.strftime("%Y-%m-%d %H:%M", time.localtime(s.oldest)),
        )
        for state, s in rows
    ]
    print(render_table(["agent", "state", "files", "lines", "oldest"], out, 0))


@spool_app.command("retry")
def spool_retry(ctx: typer.Context) -> None:
    """Return rejected records to the spool, so that the next replay tries them again."""
    files, lines = Spool(command_config(ctx).spool_dir).retry_failed()
    if not lines:
        print("no rejected records")
        return
    print(
        f"returned {lines} rejected record(s) from {files} file(s) to the spool; "
        "replay them with `mem ingest --spool`"
    )


def render_table(columns: Sequence[str], rows: Sequence[Sequence[Any]], max_width: int) -> str:
    if not columns:
        return "OK"

    def cell(value: Any) -> str:
        text = "NULL" if value is None else str(value).replace("\n", "\\n")
        if max_width and len(text) > max_width:
            return text[: max_width - 1] + "…"
        return text

    body = [[cell(v) for v in row] for row in rows]
    widths = [max([len(col)] + [len(r[i]) for r in body]) for i, col in enumerate(columns)]
    lines = [
        " | ".join(col.ljust(w) for col, w in zip(columns, widths, strict=True)),
        "-+-".join("-" * w for w in widths),
    ]
    lines += [" | ".join(v.ljust(w) for v, w in zip(r, widths, strict=True)) for r in body]
    lines.append(f"({len(rows)} row{'' if len(rows) == 1 else 's'})")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return its exit code. Expected failures print one line, not a traceback."""
    args = list(sys.argv[1:] if argv is None else argv)
    try:
        app(args=args, prog_name="mem")
    except SystemExit as exc:
        if exc.code is None or isinstance(exc.code, int):
            code = exc.code or 0
            # A usage error exits 2, which a harness reads from a hook as "block the agent".
            return 1 if code == 2 and runs_hook(args) else code
        print(exc.code, file=sys.stderr)
        return 1
    except (AgentMemoryError, ConfigError, ToolError) as exc:
        print(f"mem: {exc}", file=sys.stderr)
        return 1
    except duckdb.Error as exc:
        print(f"mem: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
