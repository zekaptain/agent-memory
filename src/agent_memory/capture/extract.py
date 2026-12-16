"""Local loopback-only friction-gated background memory extraction for turns and compaction.

Never sends text off-machine (loopback endpoints only, even if remote judge egress is enabled),
redacts before calling the model, validates exact values deterministically via
`admission.exact_values`, and enforces split governance standing:
- `explicit_user`: only when both the deterministic user cue and the model agree on a user turn
  (`trust_level="user"`, active unless caught by `quarantine.py`).
- `inferred` / compaction: always `trust_level="tool"` (starts quarantined pending human review).
"""

from __future__ import annotations

import contextlib
import os
import queue
import re
import sys
import threading
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, TextIO

from .. import endpoints, model_call
from ..admission import exact_values
from ..config import Config
from ..mcp_server.tools import MemoryTools
from ..scopes import STACK_SCOPE_PREFIX, normalize_stack_scope
from . import ids
from .session import Observed

EXTRACT_MODEL_ENV = "AGENT_MEMORY_EXTRACT_MODEL"
EXTRACT_TIMEOUT_ENV = "AGENT_MEMORY_EXTRACT_TIMEOUT"
DEFAULT_EXTRACT_MODEL = "ollama:gemma4:26b"
DEFAULT_EXTRACT_TIMEOUT = 30.0
MAX_EXTRACTED_ITEMS = 5
MAX_SOURCE_CHARS = 8000
MAX_QUEUE_SIZE = 64

EXTRACT_OBSERVED = Observed("mem-extract", "record", "mem_extract_v1", ())

ALLOWED_MEMORY_TYPES = frozenset({"fact", "preference", "decision", "procedure", "observation"})

_EXPLICIT_USER_CUES = re.compile(
    r"\b("
    r"remember(?:\s+that|\s+this|\s+to)?|"
    r"don't\s+forget|do\s+not\s+forget|never\s+forget|"
    r"always\s+use|never\s+use|please\s+always|please\s+never|"
    r"from\s+now\s+on|going\s+forward|keep\s+in\s+mind|note\s+that|"
    r"i\s+prefer|my\s+preference|we\s+prefer|our\s+preference|"
    r"save\s+this|store\s+this|we\s+decided|our\s+convention|"
    r"don't\s+use|do\s+not\s+use|make\s+sure\s+to"
    r")\b|"
    r"(?:^|\n)\s*(?:important|rule|convention|decision|preference)\s*:",
    re.IGNORECASE,
)

_DURABLE_SIGNAL_CUES = re.compile(
    r"\b("
    r"instead\s+of|rather\s+than|actually,|no,\s+use|"
    r"runs\s+on|port\s+\d+|hosted\s+at|lives\s+in|located\s+at|"
    r"depends\s+on|owned\s+by|replaced\s+by|switched\s+to|migrated\s+to|"
    r"must\s+be|requires\s+|workaround|gotcha|caveat|pitfall|constraint|"
    r"canonical|invariant|never\s+modify|forbidden"
    r")\b",
    re.IGNORECASE,
)

EXTRACT_SCHEMA = model_call.Schema(
    name="memory_extract_v1",
    schema={
        "type": "object",
        "additionalProperties": False,
        "required": ["items"],
        "properties": {
            "items": {
                "type": "array",
                "maxItems": MAX_EXTRACTED_ITEMS,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["standing", "type", "content"],
                    "properties": {
                        "standing": {"type": "string", "enum": ["explicit_user", "inferred"]},
                        "type": {
                            "type": "string",
                            "enum": ["fact", "preference", "decision", "procedure", "observation"],
                        },
                        "content": {"type": "string"},
                        "key": {"type": ["string", "null"]},
                        "scope": {"type": ["string", "null"]},
                        "importance": {"type": "number"},
                        "confidence": {"type": "number"},
                        "relation": {
                            "type": ["object", "null"],
                            "additionalProperties": False,
                            "required": ["subject", "predicate", "object"],
                            "properties": {
                                "subject": {"type": "string"},
                                "predicate": {"type": "string"},
                                "object": {"type": "string"},
                                "subject_type": {"type": ["string", "null"]},
                                "object_type": {"type": ["string", "null"]},
                            },
                        },
                    },
                },
            }
        },
    },
)

_TURN_SYSTEM_PROMPT = (
    "You extract durable, reusable developer memories from a single coding-session turn. "
    "Return JSON matching the schema with an `items` array (empty array if nothing is durable). "
    "Only extract stable preferences, project conventions, architectural decisions, concrete "
    "environment facts, or reusable procedures. Skip one-off task instructions, greetings, "
    "ephemeral debugging output, or guesses. Copy exact commands, flags, file paths, ports, "
    "and identifiers verbatim from the text; never invent values not present in the text. "
    "Mark `standing` as `explicit_user` ONLY when the user explicitly states a rule, preference, "
    "or instruction to remember; otherwise mark `inferred`. "
    "Set `scope` to `null` (current project) for repo-specific facts or conventions, "
    "`stack:<name>` (for example `stack:python`, `stack:marimo`, `stack:pytorch`, "
    "`stack:typescript`, `stack:react`) for cross-project language/framework/domain rules, "
    "and `global` ONLY for stack-agnostic user preferences."
)

_COMPACT_SYSTEM_PROMPT = (
    "You extract durable decisions, facts, lessons, and entity relations from a session "
    "compaction summary. Return JSON matching the schema with an `items` array (empty if none). "
    "Keep each item concise (1-2 sentences) and grounded verbatim in exact commands, paths, "
    "identifiers, and numbers present in the summary. Never invent details not in the summary. "
    "Mark every item `standing`: `inferred`. "
    "Set `scope` to `null` (current project) for repo-specific items, `stack:<name>` for "
    "cross-project language/framework/domain rules, and `global` only for stack-agnostic "
    "user preferences."
)


@dataclass(frozen=True)
class FrictionDecision:
    should_extract: bool
    has_explicit_cue: bool
    reason: str


@dataclass(frozen=True)
class ExtractOutcome:
    status: Literal[
        "extracted",
        "no_items",
        "skipped_friction",
        "skipped_short",
        "disabled",
        "forbidden_remote",
        "model_error",
    ]
    written: int = 0
    deduplicated: int = 0
    queued: int = 0
    dropped_exact_values: int = 0
    dropped_invalid: int = 0
    memory_ids: tuple[str, ...] = ()
    error: str | None = None


@dataclass(frozen=True)
class ExtractJob:
    kind: Literal["extract_turn", "checkpoint_compact"]
    harness_session_id: str
    project: str | None
    cwd: str | None
    text: str
    assistant_text: str | None = None
    source_key: str | None = None
    scope: str | None = None
    force: bool = False


def classify_turn_friction(text: str, *, force: bool = False) -> FrictionDecision:
    """Cheap deterministic pre-filter deciding whether a user turn warrants local extraction."""
    stripped = (text or "").strip()
    if not stripped:
        return FrictionDecision(False, False, "empty")
    explicit = bool(_EXPLICIT_USER_CUES.search(stripped))
    if force:
        return FrictionDecision(True, explicit, "forced")
    if explicit and len(stripped) >= 16:
        return FrictionDecision(True, True, "explicit_user_cue")
    if len(stripped) < 24:
        return FrictionDecision(False, False, "too_short")
    if _DURABLE_SIGNAL_CUES.search(stripped):
        return FrictionDecision(True, False, "durable_signal_cue")
    return FrictionDecision(False, False, "no_signal")


def resolve_local_server(
    model_spec: str | None = None,
    *,
    timeout: float | None = None,
) -> tuple[model_call.Server | None, str | None]:
    """Resolve a strictly loopback-only model server for background extraction.

    Returns `(server, error_status)` where `error_status` is `"disabled"` or
    `"forbidden_remote"` when extraction must not run.
    """
    raw = (
        os.environ.get(EXTRACT_MODEL_ENV, DEFAULT_EXTRACT_MODEL)
        if model_spec is None
        else model_spec
    ).strip()
    if not raw or raw.lower() in {"off", "none", "disabled"}:
        return None, "disabled"

    effective_timeout = timeout
    if effective_timeout is None:
        raw_timeout = os.environ.get(EXTRACT_TIMEOUT_ENV, "").strip()
        try:
            effective_timeout = float(raw_timeout) if raw_timeout else DEFAULT_EXTRACT_TIMEOUT
        except ValueError:
            effective_timeout = DEFAULT_EXTRACT_TIMEOUT
    effective_timeout = max(1.0, effective_timeout)

    if ":" not in raw:
        provider, model_name = "ollama", raw
    else:
        provider, model_name = raw.split(":", 1)
        provider = provider.strip().lower()
        model_name = model_name.strip()

    if not model_name:
        return None, "disabled"

    if provider == "ollama":
        host = os.environ.get("OLLAMA_HOST", endpoints.OLLAMA_HOST).rstrip("/")
        if not endpoints.is_loopback(host):
            return None, "forbidden_remote"
        return model_call.Ollama(model=model_name, host=host, timeout=effective_timeout), None

    if provider == "llamacpp":
        host = os.environ.get("LLAMACPP_HOST", endpoints.LLAMACPP_HOST).rstrip("/")
        if not endpoints.is_loopback(host):
            return None, "forbidden_remote"
        return model_call.LlamaCpp(model=model_name, host=host, timeout=effective_timeout), None

    # OpenRouter or any unknown remote provider is unconditionally forbidden for auto-capture.
    return None, "forbidden_remote"


def _normalize_extracted_scope(raw_scope: Any, fallback: str | None) -> str | None:
    candidate = raw_scope.strip() if isinstance(raw_scope, str) and raw_scope.strip() else None
    if candidate is not None:
        if candidate.lower().startswith(STACK_SCOPE_PREFIX):
            try:
                return normalize_stack_scope(candidate)
            except ValueError:
                candidate = None
        else:
            return candidate
    if fallback is not None:
        fb = fallback.strip()
        if fb.lower().startswith(STACK_SCOPE_PREFIX):
            try:
                return normalize_stack_scope(fb)
            except ValueError:
                return None
        return fb or None
    return None


def _clamp_unit(value: Any, default: float) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return default
    if numeric < 0.0:
        return 0.0
    if numeric > 1.0:
        return 1.0
    return numeric


def _check_item_exact_values(
    content: str,
    relation: Mapping[str, Any] | None,
    source_text: str,
) -> bool:
    """Verify every exact value in `content` (and `relation`) appears in the redacted source.

    Unlike `check_exact_values` for post-hoc projections, the extractor only sees redacted text,
    so a `[REDACTED:...]` marker in `source_text` must not excuse hallucinated values.
    """
    for value in exact_values.extract_values(content):
        if not exact_values._value_in_text(value, source_text):
            return False
    if relation is not None:
        rel_text = " ".join(
            str(relation.get(k) or "") for k in ("subject", "predicate", "object")
        ).strip()
        for value in exact_values.extract_values(rel_text):
            if not exact_values._value_in_text(value, source_text):
                return False
    return True


def _validate_relation(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        return None
    subject = raw.get("subject")
    predicate = raw.get("predicate")
    obj = raw.get("object")
    if not all(isinstance(v, str) and v.strip() for v in (subject, predicate, obj)):
        return None
    rel: dict[str, Any] = {
        "subject": str(subject).strip(),
        "predicate": str(predicate).strip(),
        "object": str(obj).strip(),
    }
    for opt_key in ("subject_type", "object_type"):
        val = raw.get(opt_key)
        if isinstance(val, str) and val.strip():
            rel[opt_key] = val.strip()
    return rel


def extract_and_store(
    tools: MemoryTools,
    job: ExtractJob,
    *,
    server: model_call.Server | None = None,
    model_spec: str | None = None,
) -> ExtractOutcome:
    """Run redaction, friction gating, local extraction, exact-value checks, and writes."""
    redact = tools.redactor()
    redacted_primary = redact.text((job.text or "").strip())[0][:MAX_SOURCE_CHARS]
    redacted_assistant = (
        redact.text(job.assistant_text.strip())[0][: MAX_SOURCE_CHARS // 2]
        if job.assistant_text and job.assistant_text.strip()
        else None
    )

    has_explicit_cue = False
    if job.kind == "extract_turn":
        decision = classify_turn_friction(redacted_primary, force=job.force)
        if not decision.should_extract:
            return ExtractOutcome(status="skipped_friction")
        has_explicit_cue = decision.has_explicit_cue
        system_prompt = _TURN_SYSTEM_PROMPT
        if redacted_assistant:
            source_for_prompt = f"User:\n{redacted_primary}\n\nAssistant:\n{redacted_assistant}"
            source_for_check = f"{redacted_primary}\n{redacted_assistant}"
        else:
            source_for_prompt = f"User:\n{redacted_primary}"
            source_for_check = redacted_primary
    else:
        if len(redacted_primary) < 40 and not job.force:
            return ExtractOutcome(status="skipped_short")
        system_prompt = _COMPACT_SYSTEM_PROMPT
        source_for_prompt = f"Compaction summary:\n{redacted_primary}"
        source_for_check = redacted_primary

    resolved_server = server
    if resolved_server is None:
        resolved_server, status = resolve_local_server(model_spec)
        if resolved_server is None:
            return ExtractOutcome(
                status="forbidden_remote" if status == "forbidden_remote" else "disabled"
            )
    elif not getattr(resolved_server, "local", False):
        return ExtractOutcome(status="forbidden_remote")
    else:
        url = getattr(resolved_server, "url", None)
        if isinstance(url, str) and not endpoints.is_loopback(url):
            return ExtractOutcome(status="forbidden_remote")

    ask = model_call.Ask(
        prompt=source_for_prompt,
        system=system_prompt,
        budget=512,
        temperature=0,
        shape=EXTRACT_SCHEMA,
        think=False,
    )
    try:
        result = model_call.call(
            resolved_server,
            ask,
            who="memory_extractor",
            wider=1024,
            drop_thinking=True,
        )
    except model_call.ModelCallError as exc:
        return ExtractOutcome(status="model_error", error=str(exc))

    raw_items = result.data.get("items")
    if not isinstance(raw_items, list) or not raw_items:
        return ExtractOutcome(status="no_items")

    source_event_ids: list[str] | None = None
    if job.source_key and job.source_key.strip():
        event_kind = "user_msg" if job.kind == "extract_turn" else "session_compact"
        source_event_ids = [
            ids.event_id(tools.agent_id, tools.harness_session_id, event_kind, job.source_key)
        ]

    written = 0
    deduplicated = 0
    queued = 0
    dropped_exact = 0
    dropped_invalid = 0
    memory_ids: list[str] = []

    for entry in raw_items[:MAX_EXTRACTED_ITEMS]:
        if not isinstance(entry, Mapping):
            dropped_invalid += 1
            continue
        raw_content = entry.get("content")
        if not isinstance(raw_content, str) or not raw_content.strip():
            dropped_invalid += 1
            continue
        content = raw_content.strip()
        raw_type = str(entry.get("type") or "fact").strip().lower()
        memory_type = raw_type if raw_type in ALLOWED_MEMORY_TYPES else "fact"
        relation = _validate_relation(entry.get("relation"))

        if not _check_item_exact_values(content, relation, source_for_check):
            dropped_exact += 1
            continue

        standing = str(entry.get("standing") or "inferred").strip().lower()
        if job.kind == "extract_turn" and has_explicit_cue and standing == "explicit_user":
            trust_level = "user"
            default_importance = 0.7
            default_confidence = 0.85
        else:
            trust_level = "tool"
            default_importance = 0.5
            default_confidence = 0.65

        raw_key = entry.get("key")
        key = raw_key.strip() if isinstance(raw_key, str) and raw_key.strip() else None
        item_scope = _normalize_extracted_scope(entry.get("scope"), job.scope)
        importance = _clamp_unit(entry.get("importance"), default_importance)
        confidence = _clamp_unit(entry.get("confidence"), default_confidence)

        res = tools.memory_write(
            content=content,
            memory_type=memory_type,
            relation=relation,
            scope=item_scope,
            key=key,
            confidence=confidence,
            importance=importance,
            trust_level=trust_level,
            source_event_ids=source_event_ids,
        )
        mid = res.get("memory_id")
        if isinstance(mid, str) and mid:
            memory_ids.append(mid)
        if res.get("queued"):
            queued += 1
        elif res.get("deduplicated"):
            deduplicated += 1
        else:
            written += 1

    return ExtractOutcome(
        status="extracted" if (written or deduplicated or queued) else "no_items",
        written=written,
        deduplicated=deduplicated,
        queued=queued,
        dropped_exact_values=dropped_exact,
        dropped_invalid=dropped_invalid,
        memory_ids=tuple(memory_ids),
    )


@dataclass
class _SessionSlot:
    in_flight: bool = False
    pending: deque[ExtractJob] = field(default_factory=lambda: deque(maxlen=4))


class ExtractionQueue:
    """Single-flight-per-session daemon worker queue for non-blocking bridge capture ops."""

    def __init__(
        self,
        cfg: Config,
        agent_id: str,
        *,
        stderr: TextIO | None = None,
        runner: Callable[[MemoryTools, ExtractJob], ExtractOutcome] | None = None,
    ) -> None:
        self.cfg = cfg
        self.agent_id = agent_id
        self._stderr = stderr
        self._runner = runner or extract_and_store
        self._lock = threading.Lock()
        self._slots: dict[str, _SessionSlot] = {}
        self._ready: queue.Queue[str | None] = queue.Queue(maxsize=MAX_QUEUE_SIZE)
        self._idle = threading.Condition(self._lock)
        self._active = 0
        self._closed = False
        self._worker: threading.Thread | None = None
        self.outcomes: list[ExtractOutcome] = []

    def _ensure_worker_locked(self) -> None:
        if self._worker is None or not self._worker.is_alive():
            self._worker = threading.Thread(
                target=self._run_loop,
                name="agent-memory-extract",
                daemon=True,
            )
            self._worker.start()

    def enqueue(self, job: ExtractJob) -> bool:
        """Enqueue `job` without blocking, preserving single-flight order per session."""
        with self._lock:
            if self._closed:
                return False
            self._ensure_worker_locked()
            slot = self._slots.get(job.harness_session_id)
            if slot is None:
                slot = _SessionSlot()
                self._slots[job.harness_session_id] = slot
            already_scheduled = slot.in_flight or bool(slot.pending)
            slot.pending.append(job)
            if not already_scheduled:
                try:
                    self._ready.put_nowait(job.harness_session_id)
                except queue.Full:
                    slot.pending.pop()
                    return False
                self._active += 1
            return True

    def drain(self, timeout: float = 5.0) -> bool:
        """Wait until all queued jobs complete (intended for tests)."""
        with self._lock:
            return self._idle.wait_for(lambda: self._active == 0, timeout=timeout)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._slots.clear()
        with contextlib.suppress(queue.Full):
            self._ready.put_nowait(None)

    def _run_loop(self) -> None:
        while True:
            session_key = self._ready.get()
            if session_key is None:
                return
            while True:
                with self._lock:
                    if self._closed:
                        self._active = 0
                        self._idle.notify_all()
                        return
                    slot = self._slots.get(session_key)
                    if slot is None or not slot.pending:
                        if slot is not None:
                            slot.in_flight = False
                            self._slots.pop(session_key, None)
                        self._active = max(0, self._active - 1)
                        self._idle.notify_all()
                        break
                    job = slot.pending.popleft()
                    slot.in_flight = True

                self._execute(job)

    def _execute(self, job: ExtractJob) -> None:
        tools = MemoryTools(
            self.cfg,
            self.agent_id,
            harness_session_id=job.harness_session_id,
            project=job.project,
            cwd=job.cwd,
            observed=EXTRACT_OBSERVED,
        )
        try:
            outcome = self._runner(tools, job)
            with self._lock:
                self.outcomes.append(outcome)
        except Exception as exc:
            err_stream = sys.stderr if self._stderr is None else self._stderr
            with contextlib.suppress(OSError):
                print(
                    f"mem extract: {type(exc).__name__}: {exc}",
                    file=err_stream,
                    flush=True,
                )
        finally:
            with contextlib.suppress(Exception):
                tools.close()
