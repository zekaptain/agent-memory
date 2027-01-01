"""The production admission commands. Experiment commands remain sealed."""

from __future__ import annotations

import json
import sys
from collections.abc import Generator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import typer

from ..config import Config, command_config
from ..db import MemoryClient, sql_literal
from ..judge.store import JudgeError, lock
from . import DEFAULT_DRAFTER
from .store import AdmissionStore

admit_app = typer.Typer(
    help="Admit lessons drafted from captured turns into production memory.", no_args_is_help=True
)
DEFAULT_BACKEND = "llm:gemma4:26b"
DEFAULT_EMBEDDER = "ollama:nomic-embed-text"


def _config(ctx: typer.Context) -> Config:
    from .ledger import ADMISSION_AGENT

    cfg = command_config(ctx)
    with MemoryClient.from_config(cfg) as client:
        _, rows = client.query(
            f"SELECT agent_id FROM agents WHERE agent_id = {sql_literal(ADMISSION_AGENT)}"
        )
    if not rows:
        raise JudgeError(
            f"admission agent is missing; stop the server, run mem --home {cfg.home} migrate, "
            "then restart the server"
        )
    return cfg


@contextmanager
def _locked(cfg: Config) -> Generator[AdmissionStore]:
    """One admission command at a time. A second one is refused at once."""
    store = AdmissionStore(cfg)
    with lock(store.root / ".lock", wait=False) as held:
        if not held:
            raise JudgeError("another admission command is running; finish it before retrying")
        yield store


@admit_app.command("import-labels")
def import_command(
    ctx: typer.Context,
    source: Annotated[Path, typer.Option("--from", help="Frozen v4 experiment run directory.")],
    backend: Annotated[
        str, typer.Option(help="The judge whose answers to import.")
    ] = DEFAULT_BACKEND,
    embedder: Annotated[str, typer.Option()] = DEFAULT_EMBEDDER,
) -> None:
    """Import exact-draft human labels, not model judgments."""
    from .examples import import_labels

    cfg = _config(ctx)
    with _locked(cfg):
        count = import_labels(
            cfg, source.expanduser().resolve(), backend=backend, embedder=embedder
        )
    print(f"Imported {count} labeled draft(s).")


@admit_app.command("fit")
def fit_command(
    ctx: typer.Context,
    backend: Annotated[str, typer.Option()] = DEFAULT_BACKEND,
    embedder: Annotated[str, typer.Option()] = DEFAULT_EMBEDDER,
    similarity_floor: Annotated[float, typer.Option(min=0, max=1)] = 0.35,
) -> None:
    """Fit on calibration labels and measure untouched held-out labels."""
    from .fit import fit_approver

    cfg = _config(ctx)
    with _locked(cfg):
        model = fit_approver(
            cfg, backend=backend, embedder=embedder, similarity_floor=similarity_floor
        )
    print(f"Fitted approver {model['version']}.")
    print(json.dumps(model["metrics"], indent=2, sort_keys=True))


@admit_app.command("status")
def status_command(ctx: typer.Context) -> None:
    """Show mode, fitted metrics and the capture watermark."""
    cfg = _config(ctx)
    store = AdmissionStore(cfg)
    result = {**store.read_state(), "examples": len(store.read_examples())}
    if store.approver_path.exists():
        model = store.read_approver()
        result.update(
            backend=model["backend"], embedder=model["embedder"], metrics=model["metrics"]
        )
    print(json.dumps(result, indent=2, sort_keys=True))


@admit_app.command("enable")
def enable_command(
    ctx: typer.Context,
    shadow: Annotated[bool, typer.Option("--shadow")] = False,
    auto: Annotated[bool, typer.Option("--auto")] = False,
    min_writes: Annotated[int, typer.Option(min=1, help="Minimum scored held-out writes.")] = 20,
) -> None:
    """Choose shadow or guarded automatic approval."""
    from . import approver

    cfg = _config(ctx)
    if shadow == auto:
        raise typer.BadParameter("choose exactly one of --shadow or --auto")
    with _locked(cfg) as store:
        model = store.read_approver()
        approver.validate_model(model)
        if auto:
            approver.validate_examples(model, store.read_examples())
        if auto and not approver.can_auto(model, min_writes=min_writes):
            raise JudgeError(
                f"auto requires held-out precision >= 0.8 over at least {min_writes} scored "
                "held-out writes; collect human labels and run mem admit fit"
            )
        store.write_state(
            mode="auto" if auto else "shadow",
            approver_version=model["version"],
            min_writes=min_writes,
        )
    print("Admission mode: " + ("auto" if auto else "shadow"))


@admit_app.command("run")
def run_command(
    ctx: typer.Context,
    day: Annotated[str | None, typer.Option(help="UTC day; defaults to today.")] = None,
    drafter: Annotated[str, typer.Option()] = DEFAULT_DRAFTER,
    backend: Annotated[
        str | None, typer.Option(help="Must match the judge the approver was fitted with.")
    ] = None,
) -> None:
    """Draft and judge captured turns, then admit the surviving lessons as memories."""
    from .run import run_day

    cfg = _config(ctx)
    with _locked(cfg):
        result = run_day(
            cfg, day=day, drafter=drafter, backend=backend, log=lambda s: print(s, flush=True)
        )
    failed = int(result.get("failed", 0))
    suffix = f", {failed} failed" if failed else ""
    print(
        f"Admission {result['day']}: {result['processed']} processed{suffix} ({result['mode']}); "
        f"{result['exact_values_failed']} of {result['lessons']} "
        "lesson(s) failed exact-value check."
    )
    if failed:
        print(
            f"{failed} admission item(s) failed; check the warnings above, "
            "then rerun mem admit run to resume",
            file=sys.stderr,
        )
        raise typer.Exit(1)


@admit_app.command("report")
def report_command(
    ctx: typer.Context,
    day: Annotated[
        str | None, typer.Option(help="UTC admission day; omit to include every day.")
    ] = None,
) -> None:
    """Report daily exact-value check counts and retirement rates over examples."""
    from .report import admission_report

    cfg = _config(ctx)
    print(json.dumps(admission_report(cfg, day=day), indent=2, sort_keys=True))


@admit_app.command("yield")
def yield_command(
    ctx: typer.Context,
    day: Annotated[
        str | None, typer.Option(help="UTC admission day; omit to include every day.")
    ] = None,
    run_dir: Annotated[
        Path | None,
        typer.Option(
            "--run",
            help="Specific admission day or judge experiment run directory to audit.",
        ),
    ] = None,
    direct: Annotated[
        bool,
        typer.Option(
            "--direct",
            help="Read the stopped database file directly (read-only) instead of mem serve.",
        ),
    ] = False,
    no_ledger: Annotated[
        bool,
        typer.Option(
            "--no-ledger",
            help="Audit run files only without querying the ledger database.",
        ),
    ] = False,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Print machine-readable JSON instead of Rich tables."),
    ] = False,
) -> None:
    """Measure projection clipping loss, exact-value failures, and admission yield read-only."""
    from .report import render_yield_audit, yield_audit

    if day is not None and run_dir is not None:
        raise typer.BadParameter("pass at most one of --day or --run")
    if direct and no_ledger:
        raise typer.BadParameter("choose at most one of --direct or --no-ledger")
    cfg = command_config(ctx)
    report = yield_audit(cfg, day=day, run_dir=run_dir, direct=direct, no_ledger=no_ledger)
    if as_json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        render_yield_audit(report)


@admit_app.command("review")
def review_command(
    ctx: typer.Context,
    day: Annotated[str | None, typer.Option(help="UTC admission day; defaults to today.")] = None,
    discards: Annotated[int, typer.Option(min=0)] = 30,
    seed: Annotated[int, typer.Option()] = 1,
    limit: Annotated[int | None, typer.Option(min=1)] = None,
    plain: Annotated[bool, typer.Option("--plain")] = False,
    again: Annotated[bool, typer.Option("--again", help="Show answered lessons again.")] = False,
) -> None:
    """Rate blinded lessons, including a seeded sample of discarded ones."""
    from .review import review_day

    cfg = _config(ctx)
    with _locked(cfg):
        result = review_day(
            cfg,
            day or datetime.now(UTC).strftime("%Y-%m-%d"),
            discards=discards,
            seed=seed,
            limit=limit,
            plain=plain,
            again=again,
        )
    print(f"Reviewed {result['reviewed']}, skipped {result['skipped']}.")
