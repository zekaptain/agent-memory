"""Read-only measurement of projection clipping loss, exact-value failures, and admission yield.

Reads captured ledger events (via Quack `MemoryClient` or `open_direct(..., read_only=True)`)
and admission/judge run artifacts without creating directories, mutating files, writing ledger
rows, or making model calls. Reports only aggregate counts, rates, durations, and reason
categories — never raw session text, lesson text, or free-text human notes.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from ..config import Config
from ..db import MemoryClient, open_direct, sql_literal
from ..judge.drafter import draft_hash
from ..judge.projection import (
    CONTENT_SQL,
    PROJECTION_BOUNDS,
    PROJECTION_VERSION,
    FullEvent,
    ProjectionClipping,
    diagnose_projection,
    diagnose_projection_text,
)
from ..judge.provenance import (
    CALLERS_SQL,
    HUMAN,
    SUMMARY_MIGRATION,
    Caller,
    caller_from_start,
    strip_harness_blocks,
)
from ..judge.questions import TURN_QUESTIONS
from ..judge.store import JudgeError, RunStore, imports_log, safe_name
from ..judge.triggers import (
    EVENTS_SQL,
    HARNESS_BLOCK_SQL,
    SNIPPET_CHARS,
    Candidate,
    TurnEvent,
    candidates_from_turns,
    parse_payload,
    read_blob,
    segment_turns,
    user_snippet,
)
from ..judge.verdict import JUDGE_AGENT
from . import AdmissionError
from .exact_values import check_draft
from .ledger import ADMISSION_AGENT
from .store import latest_examples, read_jsonl

YIELD_AUDIT_VERSION = "yield_audit_v1"

_TURN_KINDS = ("user_msg", "assistant_msg", "tool_call", "tool_result", "outcome")
_TURN_QUESTION_IDS = frozenset(q.id for q in TURN_QUESTIONS)
_EXCLUDED_AGENTS = (JUDGE_AGENT, ADMISSION_AGENT)
_EVENT_BATCH_SIZE = 400
_RULE_NEAR_LIMIT_CHARS = 270

_LEGACY_EVENTS_SQL = (
    "SELECT e.session_id::VARCHAR, s.project, e.event_id::VARCHAR, e.kind, e.seq, "
    "e.ts::VARCHAR, "
    "CASE WHEN e.kind = 'user_msg' THEN left(trim(regexp_replace(e.content, "
    + HARNESS_BLOCK_SQL
    + ", '', 'gs')), {snippet}) WHEN e.kind = 'outcome' THEN left(e.content, {snippet}) END "
    "AS snippet, "
    "CASE WHEN e.kind = 'tool_call' THEN json_object('tool_name', "
    "json_extract_string(CAST(e.payload AS JSON), '$.tool_name')) "
    "WHEN e.kind = 'tool_result' THEN json_object('is_error', "
    "json_extract(CAST(e.payload AS JSON), '$.is_error')) "
    "WHEN e.kind = 'outcome' THEN json_object('result_kind', "
    "json_extract_string(CAST(e.payload AS JSON), '$.result_kind'), 'stop_reason', "
    "json_extract_string(CAST(e.payload AS JSON), '$.stop_reason')) END::VARCHAR AS payload, "
    "e.parent_event_id::VARCHAR, s.started_at::VARCHAR, "
    "CASE WHEN e.kind = 'user_msg' AND e.truncated THEN e.blob_ref END AS blob_ref "
    "FROM events e JOIN sessions s USING (session_id) "
    "WHERE e.kind IN ({kinds}){extra} "
    "ORDER BY e.session_id, e.ts, e.seq, e.recorded_at"
)

_REASON_CATEGORIES: tuple[str, ...] = (
    "projection_clipping",
    "rule_compression",
    "clipping_and_compression",
    "ungrounded_or_false",
    "already_enforced_or_routine",
    "other_reason",
    "no_reason_recorded",
)

_CLIPPING_REASON_RE = re.compile(
    r"\b(?:"
    r"clip(?:ped|ping)?|"
    r"truncat(?:ed|ion|ing)?|"
    r"omitted(?:\s+tool)?|"
    r"elided|"
    r"projection(?:\s+cut|\s+clip\w*|\s+limit)?|"
    r"cut[\s-]+off|"
    r"dropped\s+tool|"
    r"missing\s+(?:tool\s+)?(?:output|input|call|calls|context|trace|log|error)|"
    r"lost\s+(?:tool\s+)?(?:output|input|context|error)|"
    r"incomplete\s+(?:output|context|turn|projection)"
    r")\b",
    re.IGNORECASE,
)

_COMPRESSION_REASON_RE = re.compile(
    r"\b(?:"
    r"compress(?:ed|ion|ing)?|"
    r"(?:single|one)[\s-]+sentence|"
    r"over[\s-]?simplif\w*|"
    r"over[\s-]?generaliz\w*|"
    r"too\s+(?:broad|vague|terse|short|compressed|general)|"
    r"(?:loses|lost|missing|dropped)\s+(?:exact\s+)?(?:"
    r"detail|details|nuance|caveat|caveats|condition|conditions|"
    r"exception|exceptions|exact\s+value|exact\s+values|"
    r"flag|flags|path|command|parameter|version|port|scope"
    r")|"
    r"exact[\s-]+value\w*|"
    r"paraphras\w*|"
    r"incomplete\s+rule|"
    r"half[\s-]+truth|"
    r"rule\s+(?:too\s+)?(?:short|vague|broad|incomplete)"
    r")\b",
    re.IGNORECASE,
)

_UNGROUNDED_REASON_RE = re.compile(
    r"\b(?:"
    r"ungrounded|hallucinat\w*|fabricat\w*|inaccurate|incorrect|"
    r"wrong|false|untrue|unsupported|unverified"
    r")\b",
    re.IGNORECASE,
)

_ENFORCED_OR_ROUTINE_REASON_RE = re.compile(
    r"\b(?:"
    r"already\s+enforced|enforced|routine|obvious|trivial|generic|"
    r"duplicate|redundant|stale|obsolete|outdated|noisy|noise"
    r")\b",
    re.IGNORECASE,
)

_URL_RE = re.compile(r"^https?://\S+$")
_ASSIGNMENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]*=\S+$")
_FLAG_RE = re.compile(r"^(?:--[A-Za-z][A-Za-z0-9_-]*(?:=\S+)?|-[A-Za-z])$")
_SHELL_VAR_RE = re.compile(r"^\$(?:\{[A-Za-z_][A-Za-z0-9_]*\}|[A-Za-z_][A-Za-z0-9_]*)$")
_NUMBER_RE = re.compile(r"^(?:0[xXoObB][0-9A-Fa-f_]+|\d{4}-\d{2}-\d{2}|\d+(?:\.\d+)*)$")
_COLON_SPEC_RE = re.compile(r"^[A-Za-z0-9_.-]+:[A-Za-z0-9_./-]+(?::[A-Za-z0-9_./-]+)*$")
_CLI_WORDS = frozenset(
    {
        "uv",
        "mem",
        "git",
        "pytest",
        "ruff",
        "pyrefly",
        "bun",
        "npm",
        "pnpm",
        "yarn",
        "pip",
        "pip3",
        "cargo",
        "docker",
        "podman",
        "kubectl",
        "curl",
        "wget",
        "psql",
        "sqlite3",
        "duckdb",
        "launchctl",
        "systemctl",
        "chmod",
        "chown",
        "ssh",
        "scp",
        "rsync",
        "jq",
        "rg",
        "gh",
    }
)
_IDENT_RE = re.compile(
    r"^(?:[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_-]*)+|"
    r"[A-Za-z0-9]*_[A-Za-z0-9_]+|"
    r"[A-Za-z]*[a-z][A-Z][A-Za-z0-9]*|"
    r"[A-Z]{2,}[a-z][A-Za-z0-9]*|"
    r"[A-Za-z][A-Za-z0-9_-]*\d[A-Za-z0-9_-]*)$"
)

type QueryFn = Callable[[str], tuple[list[str], list[tuple[Any, ...]]]]


@dataclass(frozen=True)
class _RunTarget:
    run_id: str
    root: Path
    kind: str  # "admission_day" or "judge_run"


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator > 0 else None


def _ratio(numerator: float | int | None, denominator: float | int | None) -> float | None:
    if numerator is None or denominator is None or denominator <= 0:
        return None
    return float(numerator) / float(denominator)


def _count_fraction(count: int, total: int) -> dict[str, Any]:
    return {"count": count, "total": total, "fraction": _rate(count, total)}


def _valid_latency_ms(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    num = float(value)
    if not math.isfinite(num) or num < 0:
        return None
    return num


def _parse_iso(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        dt = datetime.fromisoformat(value)
    except ValueError:
        return None
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


def _refuse_link(path: Path, kind: str) -> None:
    if path.is_symlink():
        raise AdmissionError(f"admission {kind} must not be symbolic links")


def _read_json_ro(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    _refuse_link(path, "files")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise AdmissionError(f"invalid JSON file: {path.name}") from None
    if not isinstance(data, dict):
        raise AdmissionError(f"expected a JSON object: {path.name}")
    return data


def _read_jsonl_ro(path: Path, *, strict: bool) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    _refuse_link(path, "files")
    if strict:
        return read_jsonl(path)
    try:
        return RunStore.read_jsonl(path, strict=False)
    except JudgeError:
        raise AdmissionError(f"invalid JSONL file: {path.name}") from None


def _read_projection_ro(run_dir: Path, item_id: str) -> str | None:
    path = run_dir / "projections" / f"{safe_name(item_id)}.txt"
    if not path.exists():
        return None
    _refuse_link(path, "files")
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return None


def _valid_exact(value: Any) -> dict[str, Any] | None:
    if isinstance(value, Mapping) and type(value.get("ok")) is bool:
        return dict(value)
    return None


def classify_missing_value_kind(token: str) -> str:
    """Classify an exact-value token into a structural kind without retaining its text."""
    stripped = token.strip()
    if not stripped:
        return "other"
    if " " in stripped:
        first = stripped.split(None, 1)[0]
        return "command" if first in _CLI_WORDS else "other"
    if _URL_RE.match(stripped):
        return "url"
    if _ASSIGNMENT_RE.match(stripped):
        return "assignment"
    if _FLAG_RE.match(stripped):
        return "flag"
    if _SHELL_VAR_RE.match(stripped):
        return "shell_var"
    if _NUMBER_RE.match(stripped):
        return "number"
    if stripped.startswith(("/", "~/", "./", "../")) or (
        "/" in stripped and not stripped.startswith("http")
    ):
        return "path"
    if stripped.startswith(".") and len(stripped) >= 3:
        return "path"
    if _COLON_SPEC_RE.match(stripped):
        return "colon_spec"
    if stripped in _CLI_WORDS:
        return "command"
    if _IDENT_RE.match(stripped):
        return "identifier"
    return "other"


def classify_retirement_reason(reason: str | None) -> str:
    """Map a human retirement/rejection note to a deterministic category (zero text leaked)."""
    text = (reason or "").strip()
    if not text or text.lower() == "human admission review":
        return "no_reason_recorded"
    is_clip = bool(_CLIPPING_REASON_RE.search(text))
    is_comp = bool(_COMPRESSION_REASON_RE.search(text))
    if is_clip and is_comp:
        return "clipping_and_compression"
    if is_clip:
        return "projection_clipping"
    if is_comp:
        return "rule_compression"
    if _UNGROUNDED_REASON_RE.search(text):
        return "ungrounded_or_false"
    if _ENFORCED_OR_ROUTINE_REASON_RE.search(text):
        return "already_enforced_or_routine"
    return "other_reason"


def _match_value_pattern(value: str) -> re.Pattern[str]:
    parts = value.split()
    body = r"\s+".join(re.escape(part) for part in parts)
    prefix = ""
    if value[0].isdigit():
        prefix = r"(?<![A-Za-z0-9])"
    elif value[0].isalpha() or value[0] == "_":
        prefix = r"(?<![A-Za-z0-9_])"
    elif value.startswith("-"):
        prefix = r"(?<![A-Za-z0-9_-])"
    elif value.startswith("."):
        prefix = r"(?<![A-Za-z0-9_])"

    suffix = ""
    if value[-1].isdigit():
        suffix = r"(?![A-Za-z0-9])"
    elif value[-1].isalpha() or value[-1] == "_":
        suffix = r"(?![A-Za-z0-9_-])" if value.startswith("-") else r"(?![A-Za-z0-9_])"

    return re.compile(prefix + body + suffix)


def _value_in_text(value: str, text: str) -> bool:
    if not value or not text:
        return False
    pattern = _match_value_pattern(value)
    if pattern.search(text):
        return True
    if '\\"' in text or "\\\\" in text:
        unescaped = text.replace('\\"', '"').replace("\\\\", "\\")
        if pattern.search(unescaped):
            return True
    return False


def _raw_turn_text(
    events: Sequence[FullEvent],
    blob_texts: Mapping[str, str] | None = None,
) -> str:
    """Assemble full unclipped turn text (excluding NEXT MESSAGE) in memory for value lookup."""
    chunks: list[str] = []
    for event in events:
        if event.kind == "user_msg":
            body, _ = strip_harness_blocks(event.content)
            if body:
                chunks.append(body)
        elif event.kind == "tool_call":
            payload = event.payload or {}
            name = payload.get("tool_name")
            if name:
                chunks.append(str(name))
            tool_input = payload.get("tool_input")
            if tool_input is not None:
                chunks.append(
                    json.dumps(tool_input, ensure_ascii=False, sort_keys=True, default=str)
                )
            if event.content:
                chunks.append(event.content)
        else:
            if event.content:
                chunks.append(event.content)
        if blob_texts and event.event_id in blob_texts:
            chunks.append(blob_texts[event.event_id])
    return "\n".join(chunks)


def _needs_blob(snippet: str | None) -> bool:
    return not snippet or snippet.lstrip().startswith("<system-")


def _start_entry(path: Path) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as fh:
            first = json.loads(fh.readline())
    except (OSError, ValueError):
        return {}
    if not isinstance(first, dict) or first.get("type") != "session_start":
        return {}
    return {
        "calling_session_id": first.get("callingSessionId"),
        "title": first.get("title"),
    }


def _has_summary_migration(query: QueryFn) -> bool:
    try:
        _, rows = query(f"SELECT 1 FROM schema_migrations WHERE version = {SUMMARY_MIGRATION}")
        return bool(rows)
    except Exception:
        return False


def _fetch_captured_candidates(
    cfg: Config,
    query: QueryFn,
) -> tuple[list[Candidate], int]:
    """Read-only segmentation of all captured non-system turns and total captured event count."""
    excluded = ", ".join(sql_literal(a) for a in _EXCLUDED_AGENTS)
    _, count_rows = query(
        "SELECT count(*) FROM events e JOIN sessions s USING (session_id) "
        f"WHERE s.agent_id NOT IN ({excluded})"
    )
    captured_events = int(count_rows[0][0]) if count_rows else 0

    has_summary = _has_summary_migration(query)
    callers: dict[str, Caller] = {}
    session_ids: list[str] = []
    if has_summary:
        transcripts: dict[str, Path] = {}
        log_path = imports_log(cfg)
        if log_path.exists() and not log_path.is_symlink():
            for row in RunStore.read_jsonl(log_path, strict=False):
                if row.get("path"):
                    transcripts[Path(str(row["path"])).stem] = Path(str(row["path"]))
        _, rows = query(f"{CALLERS_SQL} WHERE agent_id NOT IN ({excluded})")
        for sid, hsid, title, calling in rows:
            sid_str = str(sid)
            session_ids.append(sid_str)
            start = {"title": title, "calling_session_id": calling}
            if not calling and isinstance(hsid, str) and hsid in transcripts:
                start.update(_start_entry(transcripts[hsid]))
            callers[sid_str] = caller_from_start(start)
    else:
        _, rows = query(
            f"SELECT session_id::VARCHAR FROM sessions WHERE agent_id NOT IN ({excluded})"
        )
        for (sid,) in rows:
            sid_str = str(sid)
            session_ids.append(sid_str)
            callers[sid_str] = HUMAN

    if not session_ids:
        return [], captured_events

    kinds = ", ".join(f"'{k}'" for k in _TURN_KINDS)
    extra = " AND e.session_id IN (" + ", ".join(sql_literal(s) for s in session_ids) + ")"
    sql_template = EVENTS_SQL if has_summary else _LEGACY_EVENTS_SQL
    _, event_rows = query(sql_template.format(kinds=kinds, extra=extra, snippet=SNIPPET_CHARS))
    turn_rows: list[tuple[str, str | None, str | None, TurnEvent]] = []
    blob_dir = cfg.blob_dir if cfg.blob_dir.exists() else None
    for sid, project, eid, kind, seq, ts, snippet, payload, parent, started, blob_ref in event_rows:
        if blob_ref and blob_dir is not None and _needs_blob(snippet):
            snippet = user_snippet(read_blob(blob_dir, str(blob_ref)))
        turn_event = TurnEvent(
            event_id=str(eid),
            kind=str(kind),
            seq=int(seq or 0),
            ts=str(ts),
            snippet=snippet,
            payload=parse_payload(payload),
            parent_event_id=str(parent) if parent else None,
        )
        turn_rows.append((str(sid), project, str(started) if started else None, turn_event))
    turns = segment_turns(turn_rows, callers)
    return sorted(candidates_from_turns(turns), key=lambda c: c.item_id), captured_events


def _fetch_full_events_ro(
    query: QueryFn,
    event_ids: Sequence[str],
    blob_dir: Path | None,
) -> tuple[dict[str, FullEvent], dict[str, str]]:
    """Fetch FullEvent records in bounded batches, returning events and any non-user blob texts."""
    if not event_ids:
        return {}, {}
    unique_ids = list(dict.fromkeys(event_ids))
    events_by_id: dict[str, FullEvent] = {}
    blob_texts: dict[str, str] = {}
    for offset in range(0, len(unique_ids), _EVENT_BATCH_SIZE):
        batch = unique_ids[offset : offset + _EVENT_BATCH_SIZE]
        ids = ", ".join(sql_literal(eid) for eid in batch)
        _, rows = query(CONTENT_SQL.format(ids=ids))
        for eid, kind, content, payload, parent, _ts, _seq, truncated, blob_ref in rows:
            eid_str = str(eid)
            kind_str = str(kind)
            text = content or ""
            if truncated and blob_ref and blob_dir is not None:
                blob_body = read_blob(blob_dir, str(blob_ref))
                if blob_body is not None:
                    if kind_str == "user_msg":
                        text = blob_body
                    else:
                        blob_texts[eid_str] = blob_body
            events_by_id[eid_str] = FullEvent(
                eid_str, kind_str, text, parse_payload(payload), str(parent) if parent else None
            )
    return events_by_id, blob_texts


def _discover_targets(
    cfg: Config,
    *,
    day: str | None = None,
    run_dir: Path | None = None,
) -> list[_RunTarget]:
    if day is not None and run_dir is not None:
        raise AdmissionError("pass at most one of --day or --run")
    if run_dir is not None:
        resolved = run_dir.expanduser().resolve()
        _refuse_link(resolved, "directories")
        if not resolved.exists() or not resolved.is_dir():
            raise AdmissionError(f"run directory does not exist: {resolved}")
        meta = _read_json_ro(resolved / "run.json")
        if not meta:
            raise AdmissionError(f"no run.json found in {resolved}")
        is_admission = (
            "approver" in meta
            or (resolved / "admitted.jsonl").exists()
            or (resolved / "reviews.jsonl").exists()
        )
        run_id = str(meta.get("run_id") or resolved.name)
        return [_RunTarget(run_id, resolved, "admission_day" if is_admission else "judge_run")]

    days_root = cfg.home / "admission" / "days"
    if day is not None:
        try:
            if date.fromisoformat(day).isoformat() != day:
                raise ValueError
        except ValueError:
            raise AdmissionError("admission day must be YYYY-MM-DD") from None
        target = days_root / day
        if not (target / "run.json").exists():
            raise AdmissionError(f"no admission day {day}")
        return [_RunTarget(day, target, "admission_day")]

    if not days_root.exists():
        return []
    _refuse_link(days_root, "directories")
    targets: list[_RunTarget] = []
    for path in sorted(days_root.glob("*/run.json")):
        if not path.parent.is_symlink():
            targets.append(_RunTarget(path.parent.name, path.parent, "admission_day"))
    return targets


def _aggregate_clipping(
    clippings: Sequence[ProjectionClipping],
    *,
    measurement_source: str,
) -> dict[str, Any]:
    total = len(clippings)
    bounds: dict[str, dict[str, Any]] = {}
    for name, limit in PROJECTION_BOUNDS.items():
        count = sum(1 for c in clippings if c.bound_flags()[name])
        bounds[name] = {
            "limit": limit,
            "count": count,
            "total": total,
            "fraction": _rate(count, total),
        }
    any_count = sum(1 for c in clippings if c.any_clipped)
    drafter_count = sum(1 for c in clippings if c.drafter_clipped)
    total_tool_calls = sum(c.tool_calls_total for c in clippings)
    omitted_tool_calls = sum(c.tool_calls_omitted for c in clippings)
    return {
        "measurement_source": measurement_source,
        "projection_version": PROJECTION_VERSION,
        "total_turns": total,
        "any_clipped": _count_fraction(any_count, total),
        "drafter_clipped": _count_fraction(drafter_count, total),
        "bounds": bounds,
        "tool_call_details": {
            "turns_with_tool_calls": sum(1 for c in clippings if c.tool_calls_total > 0),
            "total_tool_calls": total_tool_calls,
            "omitted_tool_calls": omitted_tool_calls,
            "omitted_tool_calls_fraction": _rate(omitted_tool_calls, total_tool_calls),
            "clipped_tool_inputs": sum(c.tool_inputs_clipped for c in clippings),
            "clipped_ok_results": sum(c.ok_results_clipped for c in clippings),
            "clipped_err_results": sum(c.err_results_clipped for c in clippings),
        },
    }


def _examples_report_ro(cfg: Config, targets: Sequence[_RunTarget]) -> dict[str, Any]:
    """Read-only version of admission.report.examples_report without creating directories."""
    examples_path = cfg.home / "admission" / "examples.jsonl"
    if not examples_path.exists():
        return {
            "total": 0,
            "checked": 0,
            "unchecked": 0,
            "redacted_cited": 0,
            "failed": {"n": 0, "retired": 0, "approved": 0, "retired_rate": None},
            "passed": {"n": 0, "retired": 0, "approved": 0, "retired_rate": None},
        }
    effective = latest_examples(_read_jsonl_ro(examples_path, strict=True))
    reviewed_items = {
        str(row["item_id"]) for row in effective if row.get("memory_id") and row.get("item_id")
    }
    unique: dict[tuple[str, str], dict[str, Any]] = {}
    for row in effective:
        if not row.get("memory_id") and str(row.get("item_id") or "") in reviewed_items:
            continue
        key = (
            ("memory", str(row["memory_id"]))
            if row.get("memory_id")
            else ("exp", str(row.get("source") or row.get("id")))
        )
        previous = unique.get(key)
        if previous is None or (
            _valid_exact(previous.get("exact_values")) is None
            and _valid_exact(row.get("exact_values")) is not None
        ):
            unique[key] = row

    day_index: dict[tuple[str, str], dict[str, Any]] | None = None
    total = checked = unchecked = redacted_cited = 0
    failed = {"n": 0, "retired": 0, "approved": 0}
    passed = {"n": 0, "retired": 0, "approved": 0}
    for key in sorted(unique):
        row = unique[key]
        label = row.get("label")
        if type(label) is not bool:
            continue
        total += 1
        exact = _valid_exact(row.get("exact_values"))
        if exact is None and row.get("item_id"):
            if day_index is None:
                day_index = {}
                for target in targets:
                    if target.kind != "admission_day":
                        continue
                    for draft in _read_jsonl_ro(target.root / "drafts.jsonl", strict=True):
                        if draft.get("declined") or not draft.get("rule"):
                            continue
                        iid = draft.get("item_id")
                        if not isinstance(iid, str) or not iid:
                            continue
                        ev = _valid_exact(draft.get("exact_values"))
                        if ev is None:
                            proj = _read_projection_ro(target.root, iid)
                            if proj is not None:
                                ev = check_draft(draft, proj)
                        if ev is None:
                            continue
                        digest = draft_hash(draft.get("lesson")) or ""
                        day_index[(iid, digest)] = ev
                        day_index.setdefault((iid, ""), ev)
            iid = str(row["item_id"])
            digest = str(row.get("draft_hash") or "")
            exact = day_index.get((iid, digest)) or day_index.get((iid, ""))
        if exact is None:
            unchecked += 1
            continue
        checked += 1
        if exact.get("redacted_cited"):
            redacted_cited += 1
        bucket = passed if exact["ok"] else failed
        bucket["n"] += 1
        if label:
            bucket["approved"] += 1
        else:
            bucket["retired"] += 1

    return {
        "total": total,
        "checked": checked,
        "unchecked": unchecked,
        "redacted_cited": redacted_cited,
        "failed": {**failed, "retired_rate": _rate(failed["retired"], failed["n"])},
        "passed": {**passed, "retired_rate": _rate(passed["retired"], passed["n"])},
    }


def _verdict_llm_calls(verdict: Mapping[str, Any]) -> int:
    backend = str(verdict.get("backend") or "")
    if not backend or backend == "rules":
        return 0
    stage_a = 0 if verdict.get("stage_a_reused") else 1
    if "has_draft" in verdict:
        has_draft = bool(verdict.get("has_draft"))
    else:
        answers = verdict.get("answers")
        has_draft = (
            not bool(verdict.get("declined"))
            and isinstance(answers, Mapping)
            and any(qid not in _TURN_QUESTION_IDS for qid in answers)
        )
    stage_b = 1 if has_draft else 0
    return stage_a + stage_b


def _execute_yield_audit(
    cfg: Config,
    *,
    day: str | None = None,
    run_dir: Path | None = None,
    query: QueryFn | None = None,
) -> dict[str, Any]:
    targets = _discover_targets(cfg, day=day, run_dir=run_dir)
    blob_dir = cfg.blob_dir if cfg.blob_dir.exists() else None

    # 1. Load run artifacts strictly read-only.
    # Track per-draft records so we can correlate with clipping and raw turn events.
    draft_records: list[dict[str, Any]] = []
    items_by_id: dict[str, dict[str, Any]] = {}
    projections_by_item: dict[str, str] = {}
    admitted_memory_ids: set[str] = set()
    auto_approved_candidates: set[str] = set()
    admitted_rows_total = 0
    duplicate_confirmations = 0
    discarded_turns = 0

    # Timing and call accumulators
    drafter_calls = 0
    judge_calls = 0
    embedding_calls = 0
    drafter_ms = 0.0
    judge_ms = 0.0
    drafter_timed_rows = 0
    drafter_missing_latency = 0
    judge_timed_rows = 0
    judge_missing_latency = 0
    wall_clock_spans: list[float] = []

    # Human review records keyed by memory or day+item.
    reviews_by_key: dict[str, dict[str, Any]] = {}
    seen_action_ids: set[str] = set()
    memory_draft_info: dict[str, tuple[str, bool | None, int | None]] = {}

    for target in targets:
        strict = target.kind == "admission_day"
        run_meta = _read_json_ro(target.root / "run.json")
        run_mode = str(run_meta.get("mode") or "")
        created_at = _parse_iso(run_meta.get("created_at"))
        latest_decided: datetime | None = None

        items = _read_jsonl_ro(target.root / "items.jsonl", strict=strict)
        for item in items:
            iid = item.get("item_id")
            if isinstance(iid, str) and iid:
                items_by_id[iid] = item

        # Deduplicate drafts within a target by (item_id, drafter) keeping latest row.
        raw_drafts = _read_jsonl_ro(target.root / "drafts.jsonl", strict=strict)
        target_drafts: dict[tuple[str, str], dict[str, Any]] = {}
        for row in raw_drafts:
            iid = str(row.get("item_id") or "")
            drafter = str(row.get("drafter") or "")
            if iid:
                target_drafts[(iid, drafter)] = row

        draft_exact_by_pair: dict[tuple[str, str], dict[str, Any] | None] = {}
        draft_rule_len_by_pair: dict[tuple[str, str], int | None] = {}

        for (iid, drafter), draft in sorted(target_drafts.items()):
            drafter_calls += 1
            lat = _valid_latency_ms(draft.get("latency_ms"))
            if lat is not None:
                drafter_ms += lat
                drafter_timed_rows += 1
            else:
                drafter_missing_latency += 1

            proj_text = projections_by_item.get(iid)
            if proj_text is None:
                loaded = _read_projection_ro(target.root, iid)
                if loaded is not None:
                    projections_by_item[iid] = loaded
                    proj_text = loaded

            declined = bool(draft.get("declined")) or not (draft.get("rule") or draft.get("lesson"))
            exact: dict[str, Any] | None = None
            rule_len: int | None = None
            if not declined:
                rule_text = str(draft.get("rule") or draft.get("lesson") or "")
                rule_len = len(rule_text)
                exact = _valid_exact(draft.get("exact_values"))
                if exact is None and proj_text is not None:
                    exact = check_draft(draft, proj_text)
            draft_exact_by_pair[(iid, drafter)] = exact
            draft_rule_len_by_pair[(iid, drafter)] = rule_len
            draft_records.append(
                {
                    "run_id": target.run_id,
                    "item_id": iid,
                    "drafter": drafter,
                    "declined": declined,
                    "exact": exact,
                    "rule_len": rule_len,
                }
            )

        # Read verdicts
        verdicts_dir = target.root / "verdicts"
        verdict_files: list[Path] = []
        if verdicts_dir.exists() and not verdicts_dir.is_symlink():
            if target.kind == "admission_day":
                pinned_backend = (run_meta.get("approver") or {}).get("backend")
                if isinstance(pinned_backend, str) and pinned_backend:
                    candidate_file = verdicts_dir / f"{safe_name(pinned_backend)}.jsonl"
                    if candidate_file.exists():
                        verdict_files = [candidate_file]
            if not verdict_files:
                verdict_files = sorted(verdicts_dir.glob("*.jsonl"))

        for vpath in verdict_files:
            raw_verdicts = _read_jsonl_ro(vpath, strict=strict)
            dedup_verdicts: dict[tuple[str, str, str], dict[str, Any]] = {}
            for row in raw_verdicts:
                iid = str(row.get("item_id") or "")
                drafter = str(row.get("drafter") or "")
                backend = str(row.get("backend") or "")
                if iid:
                    dedup_verdicts[(iid, drafter, backend)] = row
            for row in dedup_verdicts.values():
                calls = _verdict_llm_calls(row)
                judge_calls += calls
                if calls > 0:
                    lat = _valid_latency_ms(row.get("latency_ms"))
                    if lat is not None:
                        judge_ms += lat
                        judge_timed_rows += 1
                    else:
                        judge_missing_latency += 1
                decided_at = _parse_iso(row.get("decided_at"))
                if decided_at is not None and (
                    latest_decided is None or decided_at > latest_decided
                ):
                    latest_decided = decided_at

        if created_at is not None and latest_decided is not None:
            span = (latest_decided - created_at).total_seconds()
            if span >= 0:
                wall_clock_spans.append(span)

        # Scores & embeddings (admission days)
        if target.kind == "admission_day":
            scores_rows = _read_jsonl_ro(target.root / "scores.jsonl", strict=True)
            dedup_scores = {
                r["item_id"]: r for r in scores_rows if isinstance(r.get("item_id"), str)
            }
            for row in dedup_scores.values():
                emb = row.get("embedding")
                if isinstance(emb, list) and len(emb) > 0:
                    embedding_calls += 1

            # Admitted outcomes
            admitted_rows = _read_jsonl_ro(target.root / "admitted.jsonl", strict=True)
            dedup_admitted = {
                r["item_id"]: r for r in admitted_rows if isinstance(r.get("item_id"), str)
            }
            admitted_rows_total += len(dedup_admitted)
            for row in dedup_admitted.values():
                mid = row.get("memory_id")
                iid = str(row.get("item_id") or "")
                if isinstance(mid, str) and mid:
                    admitted_memory_ids.add(mid)
                    if iid and mid not in memory_draft_info:
                        m_exact = next(
                            (v for (d_iid, _), v in draft_exact_by_pair.items() if d_iid == iid),
                            None,
                        )
                        m_rule_len = next(
                            (v for (d_iid, _), v in draft_rule_len_by_pair.items() if d_iid == iid),
                            None,
                        )
                        memory_draft_info[mid] = (
                            iid,
                            m_exact["ok"] if m_exact is not None else None,
                            m_rule_len,
                        )
                    if row.get("duplicate"):
                        duplicate_confirmations += 1
                    if run_mode == "auto" and row.get("action") == "write":
                        auto_approved_candidates.add(mid)
                elif row.get("action") == "discard":
                    discarded_turns += 1

            # Admission human reviews (latest completed revision per item_id)
            reviews_path = target.root / "reviews.jsonl"
            latest_reviews: dict[str, tuple[int, dict[str, Any]]] = {}
            for row in _read_jsonl_ro(reviews_path, strict=True):
                if row.get("status") != "completed":
                    continue
                iid = str(row.get("item_id") or "")
                if not iid:
                    continue
                rev = row.get("revision", 0)
                rev_int = rev if type(rev) is int else 0
                prev = latest_reviews.get(iid)
                if prev is None or rev_int >= prev[0]:
                    latest_reviews[iid] = (rev_int, row)

            for iid, (_rev, row) in latest_reviews.items():
                mid = row.get("memory_id")
                if isinstance(mid, str) and mid:
                    admitted_memory_ids.add(mid)
                action_id = str(row.get("action_id") or "")
                if action_id:
                    seen_action_ids.add(action_id)
                # Find matching draft exact check & rule length for this item in this day
                matching_exact = next(
                    (v for (d_iid, _), v in draft_exact_by_pair.items() if d_iid == iid),
                    None,
                )
                matching_rule_len = next(
                    (v for (d_iid, _), v in draft_rule_len_by_pair.items() if d_iid == iid),
                    None,
                )
                review_key = f"memory:{mid}" if mid else f"day:{target.run_id}:{iid}"
                reviews_by_key[review_key] = {
                    "label": row.get("label"),
                    "reason": row.get("note") or "",
                    "item_id": iid,
                    "memory_id": mid if isinstance(mid, str) and mid else None,
                    "exact_ok": matching_exact["ok"] if matching_exact is not None else None,
                    "rule_len": matching_rule_len,
                }
        else:
            # Judge experiment run: read human labels from labels.jsonl (v4 exact-draft labels).
            labels_path = target.root / "labels.jsonl"
            latest_labels: dict[str, dict[str, Any]] = {}
            for row in _read_jsonl_ro(labels_path, strict=False):
                iid = str(row.get("item_id") or "")
                if iid:
                    latest_labels[iid] = row
            for iid, label_row in latest_labels.items():
                item_note = str(label_row.get("note") or "")
                labeled_drafts = label_row.get("drafts")
                if not isinstance(labeled_drafts, Mapping):
                    continue
                for drafter, entry in labeled_drafts.items():
                    if not isinstance(entry, Mapping):
                        continue
                    store_exact = entry.get("store_exact")
                    if store_exact is None and "store_exact" not in entry:
                        continue
                    note = str(entry.get("note") or item_note or "")
                    exact = draft_exact_by_pair.get((iid, str(drafter)))
                    rule_len = draft_rule_len_by_pair.get((iid, str(drafter)))
                    reviews_by_key[f"judge:{target.run_id}:{iid}:{drafter}"] = {
                        "label": store_exact if type(store_exact) is bool else None,
                        "reason": note,
                        "item_id": iid,
                        "memory_id": None,
                        "exact_ok": exact["ok"] if exact is not None else None,
                        "rule_len": rule_len,
                    }

    # 2. Measure projection clipping & check missing exact values against raw events (if ledger).
    failed_items_needed: dict[str, list[dict[str, Any]]] = {}
    for rec in draft_records:
        exact = rec["exact"]
        if exact is not None and not exact["ok"]:
            failed_items_needed.setdefault(rec["item_id"], []).append(rec)

    clipping_by_item: dict[str, ProjectionClipping] = {}
    ledger_clippings: list[ProjectionClipping] = []
    captured_events: int | None = None
    captured_turns: int | None = None
    missing_origin = Counter(
        {
            "clipped_from_raw_turn": 0,
            "uncited_in_projection": 0,
            "absent_from_raw_turn": 0,
            "unverified_no_raw_events": 0,
        }
    )
    verified_failed_drafts: set[int] = set()

    def _classify_missing_for_item(
        iid: str,
        turn_events: Sequence[FullEvent],
        blob_texts: Mapping[str, str],
    ) -> None:
        recs = failed_items_needed.get(iid)
        if not recs:
            return
        raw_text = _raw_turn_text(turn_events, blob_texts)
        proj_text = projections_by_item.get(iid, "")
        for rec in recs:
            rec_id = id(rec)
            if rec_id in verified_failed_drafts:
                continue
            verified_failed_drafts.add(rec_id)
            missing_vals = rec["exact"].get("missing") or []
            for value in missing_vals:
                if not isinstance(value, str) or not value:
                    continue
                if proj_text and _value_in_text(value, proj_text):
                    missing_origin["uncited_in_projection"] += 1
                elif _value_in_text(value, raw_text):
                    missing_origin["clipped_from_raw_turn"] += 1
                else:
                    missing_origin["absent_from_raw_turn"] += 1

    if query is not None:
        candidates, captured_events = _fetch_captured_candidates(cfg, query)
        captured_turns = len(candidates)
        batch_size = 50
        for offset in range(0, len(candidates), batch_size):
            batch = candidates[offset : offset + batch_size]
            wanted_ids: list[str] = []
            for cand in batch:
                wanted_ids.extend(cand.event_ids)
                if cand.next_user_event_id:
                    wanted_ids.append(cand.next_user_event_id)
            events_map, blob_texts = _fetch_full_events_ro(query, wanted_ids, blob_dir)
            for cand in batch:
                next_user = (
                    events_map.get(cand.next_user_event_id) if cand.next_user_event_id else None
                )
                turn_events = [
                    events_map[eid]
                    for eid in cand.event_ids
                    if eid in events_map and eid != cand.next_user_event_id
                ]
                clipping = diagnose_projection(cand, turn_events, next_user)
                ledger_clippings.append(clipping)
                clipping_by_item[cand.item_id] = clipping
                if cand.item_id in failed_items_needed:
                    _classify_missing_for_item(cand.item_id, turn_events, blob_texts)

        # Also check any run items not already matched by candidate item_id via their event_ids.
        missing_run_items = [
            item for iid, item in items_by_id.items() if iid not in clipping_by_item
        ]
        for offset in range(0, len(missing_run_items), batch_size):
            batch_items = missing_run_items[offset : offset + batch_size]
            wanted_ids = []
            for item in batch_items:
                wanted_ids.extend(str(e) for e in (item.get("event_ids") or []))
                if item.get("next_user_event_id"):
                    wanted_ids.append(str(item["next_user_event_id"]))
            events_map, blob_texts = _fetch_full_events_ro(query, wanted_ids, blob_dir)
            for item in batch_items:
                iid = str(item["item_id"])
                eids = [str(e) for e in (item.get("event_ids") or [])]
                raw_next = item.get("next_user_event_id")
                next_id = str(raw_next) if raw_next else None
                if not any(eid in events_map for eid in eids):
                    continue
                cand = Candidate(
                    item_id=iid,
                    session_id=str(item.get("session_id") or ""),
                    project=item.get("project"),
                    session_started_at=item.get("session_started_at"),
                    turn_event_id=str(item.get("turn_event_id") or (eids[0] if eids else "")),
                    event_ids=eids,
                    next_user_event_id=next_id,
                    outcome_reason=item.get("outcome_reason"),
                    flags=list(item.get("flags") or []),
                    stratum=str(item.get("stratum") or "T0"),
                    facts=dict(item.get("facts") or {}),
                    caller=str(item.get("caller") or "human"),
                    caller_role=item.get("caller_role"),
                    opener_provenance=str(item.get("opener_provenance") or "human"),
                    next_provenance=item.get("next_provenance"),
                    closed_by=str(item.get("closed_by") or "outcome"),
                )
                next_user = events_map.get(next_id) if next_id else None
                turn_events = [
                    events_map[eid] for eid in eids if eid in events_map and eid != next_id
                ]
                clipping_by_item[iid] = diagnose_projection(cand, turn_events, next_user)
                if iid in failed_items_needed:
                    _classify_missing_for_item(iid, turn_events, blob_texts)

        clipping_summary = _aggregate_clipping(ledger_clippings, measurement_source="ledger_events")
    else:
        # Fallback when --no-ledger: inspect stored projection texts if present.
        text_clippings: list[ProjectionClipping] = []
        for iid, proj_text in sorted(projections_by_item.items()):
            clip = diagnose_projection_text(proj_text)
            clipping_by_item[iid] = clip
            text_clippings.append(clip)
        source = "projection_text" if text_clippings else "unavailable"
        clipping_summary = _aggregate_clipping(text_clippings, measurement_source=source)

    # Account for missing exact values whose raw turn events were unavailable.
    for rec in draft_records:
        exact = rec["exact"]
        if exact is None or exact["ok"] or id(rec) in verified_failed_drafts:
            continue
        proj_text = projections_by_item.get(rec["item_id"], "")
        for value in exact.get("missing") or []:
            if not isinstance(value, str) or not value:
                continue
            if proj_text and _value_in_text(value, proj_text):
                missing_origin["uncited_in_projection"] += 1
            else:
                missing_origin["unverified_no_raw_events"] += 1

    # 3. Query ledger memory_status and human memory_actions for admitted memories.
    ledger_status_counts = Counter({"active": 0, "quarantined": 0, "retired": 0, "other": 0})
    status_source = "run_files"
    if query is not None and admitted_memory_ids:
        status_source = "ledger"
        ids_sql = ", ".join(sql_literal(mid) for mid in sorted(admitted_memory_ids))
        _, status_rows = query(
            f"SELECT memory_id::VARCHAR, status FROM memory_status WHERE memory_id IN ({ids_sql})"
        )
        for _mid, status in status_rows:
            st = str(status)
            if st in ("active", "quarantined", "retired"):
                ledger_status_counts[st] += 1
            else:
                ledger_status_counts["other"] += 1

        # Include human approve/retire actions recorded directly in ledger (e.g. `mem review`).
        _, action_rows = query(
            "SELECT action_id::VARCHAR, memory_id::VARCHAR, action, reason "
            f"FROM memory_actions WHERE memory_id IN ({ids_sql}) "
            "AND actor = 'human' AND action IN ('approve', 'retire') "
            "ORDER BY created_at, action_id"
        )
        for action_id, mid, action, reason in action_rows:
            aid = str(action_id)
            if aid in seen_action_ids:
                continue
            seen_action_ids.add(aid)
            mid_str = str(mid)
            key = f"memory:{mid_str}"
            prev = reviews_by_key.get(key)
            info = memory_draft_info.get(mid_str)
            reviews_by_key[key] = {
                "label": action == "approve",
                "reason": str(reason or ""),
                "item_id": prev["item_id"] if prev else (info[0] if info else None),
                "memory_id": mid_str,
                "exact_ok": prev["exact_ok"] if prev else (info[1] if info else None),
                "rule_len": prev["rule_len"] if prev else (info[2] if info else None),
            }
    elif admitted_memory_ids:
        # Derive status from run files when --no-ledger is used.
        reviewed_by_mid = {
            r["memory_id"]: r["label"] for r in reviews_by_key.values() if r.get("memory_id")
        }
        for mid in admitted_memory_ids:
            label = reviewed_by_mid.get(mid)
            if label is True:
                ledger_status_counts["active"] += 1
            elif label is False:
                ledger_status_counts["retired"] += 1
            elif mid in auto_approved_candidates:
                ledger_status_counts["active"] += 1
            else:
                ledger_status_counts["quarantined"] += 1

    # 4. Aggregate exact-value verification metrics & clipping correlation.
    lessons = declined = checked = unchecked = passed = failed = redacted_cited = 0
    missing_values_total = 0
    missing_value_kinds: Counter[str] = Counter()
    clipped_checked = clipped_failed = 0
    unclipped_checked = unclipped_failed = 0
    failed_with_clipping = 0
    failed_by_bound: Counter[str] = Counter({name: 0 for name in PROJECTION_BOUNDS})

    for rec in draft_records:
        if rec["declined"]:
            declined += 1
            continue
        lessons += 1
        exact = rec["exact"]
        if exact is None:
            unchecked += 1
            continue
        checked += 1
        if exact.get("redacted_cited"):
            redacted_cited += 1
        clip = clipping_by_item.get(rec["item_id"])
        if exact["ok"]:
            passed += 1
            if clip is not None:
                if clip.any_clipped:
                    clipped_checked += 1
                else:
                    unclipped_checked += 1
        else:
            failed += 1
            for value in exact.get("missing") or []:
                if isinstance(value, str) and value:
                    missing_values_total += 1
                    missing_value_kinds[classify_missing_value_kind(value)] += 1
            if clip is not None:
                failed_with_clipping += 1
                if clip.any_clipped:
                    clipped_checked += 1
                    clipped_failed += 1
                else:
                    unclipped_checked += 1
                    unclipped_failed += 1
                flags = clip.bound_flags()
                for name in PROJECTION_BOUNDS:
                    if flags[name]:
                        failed_by_bound[name] += 1

    verified_missing = (
        missing_origin["clipped_from_raw_turn"]
        + missing_origin["uncited_in_projection"]
        + missing_origin["absent_from_raw_turn"]
    )
    exact_values_summary = {
        "lessons": lessons,
        "declined": declined,
        "checked": checked,
        "unchecked": unchecked,
        "passed": passed,
        "failed": failed,
        "failure_rate": _rate(failed, checked),
        "redacted_cited": redacted_cited,
        "missing_values_total": missing_values_total,
        "missing_value_kinds": dict(sorted(missing_value_kinds.items())),
        "missing_value_origin": {
            "clipped_from_raw_turn": missing_origin["clipped_from_raw_turn"],
            "uncited_in_projection": missing_origin["uncited_in_projection"],
            "absent_from_raw_turn": missing_origin["absent_from_raw_turn"],
            "unverified_no_raw_events": missing_origin["unverified_no_raw_events"],
            "clipped_loss_rate": _rate(missing_origin["clipped_from_raw_turn"], verified_missing),
        },
        "clipping_correlation": {
            "checked_with_clipping": clipped_checked + unclipped_checked,
            "clipped_turns": {
                "checked": clipped_checked,
                "failed": clipped_failed,
                "failure_rate": _rate(clipped_failed, clipped_checked),
            },
            "unclipped_turns": {
                "checked": unclipped_checked,
                "failed": unclipped_failed,
                "failure_rate": _rate(unclipped_failed, unclipped_checked),
            },
            "failed_on_clipped_turns": _count_fraction(clipped_failed, failed_with_clipping),
            "failed_by_bound": {name: failed_by_bound[name] for name in PROJECTION_BOUNDS},
        },
    }

    # 5. Aggregate human review and retirement reason attribution.
    approved_reviews = retired_reviews = unclear_reviews = 0
    reason_counts: Counter[str] = Counter({cat: 0 for cat in _REASON_CATEGORIES})
    ret_exact_total = ret_exact_fail = 0
    app_exact_total = app_exact_fail = 0
    ret_clip_total = ret_clip_yes = 0
    app_clip_total = app_clip_yes = 0
    ret_len_total = ret_near_limit = 0

    for review in reviews_by_key.values():
        label = review["label"]
        iid = review.get("item_id")
        clip = clipping_by_item.get(iid) if isinstance(iid, str) else None
        exact_ok = review.get("exact_ok")
        rule_len = review.get("rule_len")
        if label is True:
            approved_reviews += 1
            if exact_ok is not None:
                app_exact_total += 1
                if not exact_ok:
                    app_exact_fail += 1
            if clip is not None:
                app_clip_total += 1
                if clip.any_clipped:
                    app_clip_yes += 1
        elif label is False:
            retired_reviews += 1
            cat = classify_retirement_reason(review.get("reason"))
            reason_counts[cat] += 1
            if exact_ok is not None:
                ret_exact_total += 1
                if not exact_ok:
                    ret_exact_fail += 1
            if clip is not None:
                ret_clip_total += 1
                if clip.any_clipped:
                    ret_clip_yes += 1
            if isinstance(rule_len, int):
                ret_len_total += 1
                if rule_len >= _RULE_NEAR_LIMIT_CHARS:
                    ret_near_limit += 1
        else:
            unclear_reviews += 1

    decided_reviews = approved_reviews + retired_reviews
    retired_with_reason = retired_reviews - reason_counts["no_reason_recorded"]
    clip_attr = reason_counts["projection_clipping"] + reason_counts["clipping_and_compression"]
    comp_attr = reason_counts["rule_compression"] + reason_counts["clipping_and_compression"]
    either_attr = (
        reason_counts["projection_clipping"]
        + reason_counts["rule_compression"]
        + reason_counts["clipping_and_compression"]
    )
    human_review_summary = {
        "reviewed_total": len(reviews_by_key),
        "approved": approved_reviews,
        "retired_or_rejected": retired_reviews,
        "unclear": unclear_reviews,
        "retirement_rate": _rate(retired_reviews, decided_reviews),
        "retired_with_reason": retired_with_reason,
        "reason_categories": {cat: reason_counts[cat] for cat in _REASON_CATEGORIES},
        "attribution": {
            "projection_clipping": {
                "count": clip_attr,
                "fraction_of_retired": _rate(clip_attr, retired_reviews),
                "fraction_of_reasoned": _rate(clip_attr, retired_with_reason),
            },
            "rule_compression": {
                "count": comp_attr,
                "fraction_of_retired": _rate(comp_attr, retired_reviews),
                "fraction_of_reasoned": _rate(comp_attr, retired_with_reason),
            },
            "clipping_or_compression": {
                "count": either_attr,
                "fraction_of_retired": _rate(either_attr, retired_reviews),
                "fraction_of_reasoned": _rate(either_attr, retired_with_reason),
            },
        },
        "structural_correlates": {
            "retired_with_exact_value_failure": _count_fraction(ret_exact_fail, ret_exact_total),
            "approved_with_exact_value_failure": _count_fraction(app_exact_fail, app_exact_total),
            "retired_on_clipped_turn": _count_fraction(ret_clip_yes, ret_clip_total),
            "approved_on_clipped_turn": _count_fraction(app_clip_yes, app_clip_total),
            "retired_near_rule_char_limit": _count_fraction(ret_near_limit, ret_len_total),
        },
        "examples_exact_value_retirement": _examples_report_ro(cfg, targets),
    }

    # 6. Model-call cost, timing, and yield per local model-call hour vs zero-LLM capture.
    drafter_seconds: float | None = (
        None
        if drafter_missing_latency > 0
        else (drafter_ms / 1000.0 if drafter_timed_rows else 0.0)
    )
    judge_seconds: float | None = (
        None if judge_missing_latency > 0 else (judge_ms / 1000.0 if judge_timed_rows else 0.0)
    )
    missing_latency_rows = drafter_missing_latency + judge_missing_latency
    timed_rows = drafter_timed_rows + judge_timed_rows
    partial_recorded_seconds = (drafter_ms + judge_ms) / 1000.0 if timed_rows > 0 else None
    model_call_seconds: float | None
    model_call_hours: float | None
    if drafter_seconds is not None and judge_seconds is not None:
        total_seconds = drafter_seconds + judge_seconds
        model_call_seconds = total_seconds
        model_call_hours = total_seconds / 3600.0
    else:
        model_call_seconds = None
        model_call_hours = None

    admitted_unique = len(admitted_memory_ids)
    approved_active = ledger_status_counts["active"]
    total_model_calls = drafter_calls + judge_calls + embedding_calls
    processed_turns = admitted_rows_total if admitted_rows_total else len(items_by_id)
    run_wall_clock_seconds = sum(wall_clock_spans) if wall_clock_spans else None

    yield_and_cost_summary = {
        "runs_audited": [t.run_id for t in targets],
        "processed_turns": processed_turns,
        "model_calls": {
            "drafter": drafter_calls,
            "judge": judge_calls,
            "embedding": embedding_calls,
            "total": total_model_calls,
            "timed_rows": timed_rows,
            "missing_latency_rows": missing_latency_rows,
            "embedding_latency_recorded": False,
        },
        "timing": {
            "drafter_seconds": drafter_seconds,
            "judge_seconds": judge_seconds,
            "embedding_seconds": None,
            "model_call_seconds": model_call_seconds,
            "model_call_hours": model_call_hours,
            "partial_recorded_model_seconds": partial_recorded_seconds,
            "run_wall_clock_seconds": run_wall_clock_seconds,
        },
        "memories": {
            "status_source": status_source,
            "admitted_unique": admitted_unique,
            "approved_active": approved_active,
            "quarantined": ledger_status_counts["quarantined"],
            "retired": ledger_status_counts["retired"],
            "other_status": ledger_status_counts["other"],
            "duplicate_confirmations": duplicate_confirmations,
            "discarded_turns": discarded_turns,
        },
        "yield_metrics": {
            "admitted_per_model_hour": _ratio(admitted_unique, model_call_hours),
            "approved_per_model_hour": _ratio(approved_active, model_call_hours),
            "lessons_per_model_hour": _ratio(lessons, model_call_hours),
            "turns_per_admitted_memory": _ratio(processed_turns, admitted_unique),
            "turns_per_approved_memory": _ratio(processed_turns, approved_active),
            "model_calls_per_admitted_memory": _ratio(total_model_calls, admitted_unique),
            "model_calls_per_approved_memory": _ratio(total_model_calls, approved_active),
            "seconds_per_admitted_memory": _ratio(model_call_seconds, admitted_unique),
            "seconds_per_approved_memory": _ratio(model_call_seconds, approved_active),
        },
        "zero_llm_capture_baseline": {
            "model_calls": 0,
            "model_call_seconds": 0.0,
            "model_call_hours": 0.0,
            "captured_events": captured_events,
            "captured_turns": captured_turns,
            "events_preserved_fraction": 1.0 if captured_events and captured_events > 0 else None,
            "unclipped_turns_fraction": 1.0 if captured_turns and captured_turns > 0 else None,
        },
    }

    return {
        "version": YIELD_AUDIT_VERSION,
        "scope": {
            "day": day,
            "run_dir": str(run_dir.expanduser().resolve()) if run_dir is not None else None,
            "runs_audited": [t.run_id for t in targets],
            "ledger_queried": query is not None,
        },
        "projection_clipping": clipping_summary,
        "exact_values": exact_values_summary,
        "human_review": human_review_summary,
        "yield_and_cost": yield_and_cost_summary,
    }


def yield_audit(
    cfg: Config,
    *,
    day: str | None = None,
    run_dir: Path | None = None,
    direct: bool = False,
    no_ledger: bool = False,
) -> dict[str, Any]:
    """Run the read-only projection clipping and admission yield audit.

    Never writes to the database, creates directories, acquires write locks, or calls models.
    """
    if direct and no_ledger:
        raise AdmissionError("choose at most one of --direct or --no-ledger")
    if no_ledger:
        return _execute_yield_audit(cfg, day=day, run_dir=run_dir, query=None)
    if direct:
        con = open_direct(cfg.db_path, read_only=True)
        try:

            def direct_query(sql: str) -> tuple[list[str], list[tuple[Any, ...]]]:
                cur = con.execute(sql)
                cols = [d[0] for d in (cur.description or ())]
                return cols, cur.fetchall()

            return _execute_yield_audit(cfg, day=day, run_dir=run_dir, query=direct_query)
        finally:
            con.close()
    with MemoryClient.from_config(cfg) as client:
        return _execute_yield_audit(cfg, day=day, run_dir=run_dir, query=client.query)


def _fmt_pct(value: float | None) -> str:
    return f"{value * 100:.1f}%" if value is not None else "n/a"


def _fmt_float(value: float | None, *, digits: int = 2, suffix: str = "") -> str:
    return f"{value:.{digits}f}{suffix}" if value is not None else "n/a"


def _fmt_int(value: int | None) -> str:
    return str(value) if value is not None else "n/a"


def render_yield_audit(report: Mapping[str, Any], *, console: Console | None = None) -> None:
    """Render a yield audit dictionary as clean Rich tables (never printing raw session text)."""
    out = console or Console()
    scope = report["scope"]
    runs = ", ".join(scope["runs_audited"]) if scope["runs_audited"] else "(none)"
    out.print(
        f"Admission Projection Clipping & Yield Audit ({report['version']})",
        style="bold",
        markup=False,
    )
    out.print(
        f"Runs audited: {runs} | Ledger queried: {'yes' if scope['ledger_queried'] else 'no'}",
        style="dim",
        markup=False,
    )

    clip = report["projection_clipping"]
    clip_title = (
        f"Projection Clipping ({clip['projection_version']}, source={clip['measurement_source']})"
    )
    clip_table = Table(title=clip_title)
    clip_table.add_column("Bound")
    clip_table.add_column("Limit", justify="right")
    clip_table.add_column("Clipped / Total", justify="right")
    clip_table.add_column("Fraction", justify="right")
    for name, entry in clip["bounds"].items():
        clip_table.add_row(
            name,
            str(entry["limit"]),
            f"{entry['count']}/{entry['total']}",
            _fmt_pct(entry["fraction"]),
        )
    any_c = clip["any_clipped"]
    draft_c = clip["drafter_clipped"]
    clip_table.add_row(
        "drafter_clipped (7 bounds)",
        "-",
        f"{draft_c['count']}/{draft_c['total']}",
        _fmt_pct(draft_c["fraction"]),
    )
    clip_table.add_row(
        "any_clipped (all bounds)",
        "-",
        f"{any_c['count']}/{any_c['total']}",
        _fmt_pct(any_c["fraction"]),
    )
    tc = clip["tool_call_details"]
    clip_table.add_row(
        "omitted_tool_calls",
        "-",
        f"{tc['omitted_tool_calls']}/{tc['total_tool_calls']}",
        _fmt_pct(tc["omitted_tool_calls_fraction"]),
    )
    out.print(clip_table)

    ev = report["exact_values"]
    orig = ev["missing_value_origin"]
    corr = ev["clipping_correlation"]
    ev_table = Table(title="Exact-Value Verification & Clipping Correlation")
    ev_table.add_column("Metric")
    ev_table.add_column("Value", justify="right")
    ev_table.add_row("Lessons / Declined", f"{ev['lessons']} / {ev['declined']}")
    ev_table.add_row(
        "Checked / Failed (rate)",
        f"{ev['checked']} / {ev['failed']} ({_fmt_pct(ev['failure_rate'])})",
    )
    ev_table.add_row("Redacted cited", str(ev["redacted_cited"]))
    ev_table.add_row("Missing values total", str(ev["missing_values_total"]))
    ev_table.add_row(
        "Origin: clipped from raw turn",
        f"{orig['clipped_from_raw_turn']} ({_fmt_pct(orig['clipped_loss_rate'])})",
    )
    ev_table.add_row("Origin: uncited in projection", str(orig["uncited_in_projection"]))
    ev_table.add_row("Origin: absent from raw turn", str(orig["absent_from_raw_turn"]))
    ev_table.add_row(
        "Failure rate on clipped turns",
        f"{corr['clipped_turns']['failed']}/{corr['clipped_turns']['checked']} "
        f"({_fmt_pct(corr['clipped_turns']['failure_rate'])})",
    )
    ev_table.add_row(
        "Failure rate on unclipped turns",
        f"{corr['unclipped_turns']['failed']}/{corr['unclipped_turns']['checked']} "
        f"({_fmt_pct(corr['unclipped_turns']['failure_rate'])})",
    )
    out.print(ev_table)

    hr = report["human_review"]
    hr_table = Table(title="Human Review & Retirement Reasons")
    hr_table.add_column("Metric / Category")
    hr_table.add_column("Count", justify="right")
    hr_table.add_column("Share", justify="right")
    hr_table.add_row(
        "Approved / Retired / Unclear",
        f"{hr['approved']} / {hr['retired_or_rejected']} / {hr['unclear']}",
        _fmt_pct(hr["retirement_rate"]),
    )
    attr = hr["attribution"]
    hr_table.add_row(
        "Attributable to clipping",
        str(attr["projection_clipping"]["count"]),
        _fmt_pct(attr["projection_clipping"]["fraction_of_retired"]),
    )
    hr_table.add_row(
        "Attributable to rule compression",
        str(attr["rule_compression"]["count"]),
        _fmt_pct(attr["rule_compression"]["fraction_of_retired"]),
    )
    hr_table.add_row(
        "Attributable to clipping or compression",
        str(attr["clipping_or_compression"]["count"]),
        _fmt_pct(attr["clipping_or_compression"]["fraction_of_retired"]),
    )
    for cat, count in hr["reason_categories"].items():
        hr_table.add_row(
            f"  reason:{cat}",
            str(count),
            _fmt_pct(_rate(count, hr["retired_or_rejected"])),
        )
    out.print(hr_table)

    yc = report["yield_and_cost"]
    mc = yc["model_calls"]
    tm = yc["timing"]
    mem = yc["memories"]
    ym = yc["yield_metrics"]
    base = yc["zero_llm_capture_baseline"]
    yc_table = Table(title="Model-Call Cost & Yield vs Zero-LLM Capture")
    yc_table.add_column("Metric")
    yc_table.add_column("Admission Pipeline", justify="right")
    yc_table.add_column("Zero-LLM Capture", justify="right")
    yc_table.add_row(
        "Model calls (drafter / judge / embed)",
        f"{mc['total']} ({mc['drafter']}/{mc['judge']}/{mc['embedding']})",
        "0 (0/0/0)",
    )
    yc_table.add_row(
        "Model-call time (s / h)",
        f"{_fmt_float(tm['model_call_seconds'], suffix='s')} / "
        f"{_fmt_float(tm['model_call_hours'], digits=4, suffix='h')}",
        "0.00s / 0.0000h",
    )
    yc_table.add_row(
        "Missing latency rows",
        str(mc["missing_latency_rows"]),
        "0",
    )
    yc_table.add_row(
        "Run wall-clock span",
        _fmt_float(tm["run_wall_clock_seconds"], suffix="s"),
        "-",
    )
    yc_table.add_row(
        f"Admitted / Approved / Quarantined / Retired ({mem['status_source']})",
        f"{mem['admitted_unique']} / {mem['approved_active']} / "
        f"{mem['quarantined']} / {mem['retired']}",
        f"{_fmt_int(base['captured_turns'])} turns / {_fmt_int(base['captured_events'])} events",
    )
    yc_table.add_row(
        "Admitted memories per model-call hour",
        _fmt_float(ym["admitted_per_model_hour"]),
        "-",
    )
    yc_table.add_row(
        "Approved memories per model-call hour",
        _fmt_float(ym["approved_per_model_hour"]),
        "-",
    )
    yc_table.add_row(
        "Model calls per admitted / approved memory",
        f"{_fmt_float(ym['model_calls_per_admitted_memory'])} / "
        f"{_fmt_float(ym['model_calls_per_approved_memory'])}",
        "0 / 0",
    )
    drafter_unclipped = _rate(clip["total_turns"] - draft_c["count"], clip["total_turns"])
    yc_table.add_row(
        "Raw events / unclipped turns preserved",
        f"drafter unclipped: {_fmt_pct(drafter_unclipped)}",
        f"{_fmt_pct(base['events_preserved_fraction'])} / "
        f"{_fmt_pct(base['unclipped_turns_fraction'])}",
    )
    out.print(yc_table)
