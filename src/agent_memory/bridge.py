"""Persistent NDJSON stdio bridge (`mem bridge`) and session-start context CLI (`mem context`)."""

from __future__ import annotations

import contextlib
import json
import math
import os
import sys
import threading
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, Protocol, TextIO, TypedDict

from .adapters.base import project_of
from .adapters.droid import _NEW_SESSION as DROID_NEW_SESSION
from .adapters.droid import AGENT_ID as DROID_AGENT_ID
from .capture.extract import ExtractionQueue, ExtractJob
from .capture.pipeline import deadline_from_env
from .capture.session import Observed
from .config import Config, ConfigError
from .lifecycle import HUMAN_AGENT, LifecycleError
from .mcp_server import ranking
from .mcp_server.tools import DEFAULT_GRAPH_LIMIT, DEFAULT_LIMIT, MemoryTools, ToolError

DEFAULT_BRIDGE_AGENT = "oh-my-pi"
DEFAULT_CACHE_SIZE = 32
BRIDGE = Observed("mem-bridge", "record", "mem_bridge_v1", ())
CONTEXT = Observed("mem context", "record", "mem_cli_v1")
CONTEXT_HOOK = Observed("mem context", "hook", "mem_hook_context_v1")
_HOOK_RETRIEVAL_FOOTER_LEN = len("\nretrieval_id: ") + 36
BRIDGE_ONLY_OPS = frozenset(
    {
        "session_context",
        "memory_search",
        "prompt_context",
        "memory_inspect",
        "memory_write",
        "memory_atlas",
        "extract_turn",
        "checkpoint_compact",
    }
)
SUPPORTED_OPS = (
    frozenset(
        {
            "recall",
            "recall_events",
            "event_context",
            "remember",
            "cite",
            "review",
            "relate",
            "graph",
            "sources",
            "status",
        }
    )
    | BRIDGE_ONLY_OPS
)

_RECALL_KEYS = frozenset({"query", "scopes", "limit", "types"})
_RECALL_EVENTS_KEYS = frozenset(
    {
        "query",
        "scopes",
        "include_tools",
        "since",
        "context_window",
        "max_sessions",
        "max_chars",
    }
)
_EVENT_CONTEXT_KEYS = frozenset(
    {
        "event_id",
        "session_id",
        "before",
        "after",
        "first",
        "last",
        "scopes",
        "include_tools",
        "max_chars",
    }
)
_MEMORY_WRITE_COMMON_KEYS = frozenset(
    {
        "scope",
        "confidence",
        "importance",
        "trust_level",
        "source_event_ids",
        "valid_from",
        "expires_at",
        "valid_to",
    }
)
_REMEMBER_KEYS = _MEMORY_WRITE_COMMON_KEYS | frozenset({"content", "type", "key", "supersedes"})
_CITE_KEYS = frozenset(
    {
        "retrieval_id",
        "memory_ids",
        "context_event_ids",
        "answer_event_id",
        "answer_source_key",
        "from_hook",
    }
)
_REVIEW_KEYS = frozenset({"action", "memory_id", "reason", "related_memory_id"})
_RELATE_KEYS = _MEMORY_WRITE_COMMON_KEYS | frozenset(
    {"subject", "predicate", "object", "subject_type", "object_type", "content"}
)
_GRAPH_KEYS = frozenset({"entity", "hops", "scopes", "limit", "types"})
_SOURCES_KEYS = frozenset({"memory_id", "scopes", "include_tools", "max_events", "max_chars"})
_STATUS_KEYS: frozenset[str] = frozenset()
_SESSION_CONTEXT_KEYS = frozenset(
    {"scopes", "max_items", "max_chars", "types", "workspace_stacks", "include_diagnostics"}
)
_MEMORY_SEARCH_KEYS = frozenset(
    {
        "query",
        "scopes",
        "types",
        "limit",
        "include_events",
        "include_graph",
        "include_tools",
        "since",
        "max_chars",
    }
)
_PROMPT_CONTEXT_KEYS = frozenset(
    {
        "query",
        "scopes",
        "types",
        "exclude_memory_ids",
        "min_score",
        "max_items",
        "max_chars",
    }
)
_MEMORY_INSPECT_KEYS = frozenset(
    {
        "memory_id",
        "event_id",
        "session_id",
        "entity",
        "status",
        "scopes",
        "include_tools",
        "before",
        "after",
        "first",
        "last",
        "hops",
        "limit",
        "types",
        "max_events",
        "max_chars",
    }
)
_RELATION_KEYS = frozenset({"subject", "predicate", "object", "subject_type", "object_type"})
_MEMORY_WRITE_ITEM_KEYS = _MEMORY_WRITE_COMMON_KEYS | frozenset(
    {"content", "type", "key", "supersedes", "relation"}
)
_MEMORY_WRITE_KEYS = _MEMORY_WRITE_ITEM_KEYS | frozenset({"items"})
_MEMORY_ATLAS_KEYS = frozenset({"scopes", "types", "limit"})
_EXTRACT_TURN_KEYS = frozenset({"user_text", "assistant_text", "source_key", "scope", "force"})
_CHECKPOINT_COMPACT_KEYS = frozenset({"summary", "source_key", "scope", "force"})


class _BridgeArgError(ValueError):
    """Bad envelope or operation arguments."""


class _UnknownOpError(ValueError):
    """Unsupported operation name."""


def resolve_bridge_agent(agent_id: str | None = None) -> str:
    agent = (
        agent_id
        if agent_id is not None
        else (os.environ.get("AGENT_MEMORY_AGENT") or DEFAULT_BRIDGE_AGENT)
    )
    if not agent or not agent.strip():
        raise ConfigError("agent_id must be a non-empty registered agent")
    if agent == HUMAN_AGENT:
        raise ConfigError(
            f"agent_id={HUMAN_AGENT} is the human at the mem CLI; "
            "name the harness (for example oh-my-pi)."
        )
    return agent


def _is_valid_id(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, str):
        return True
    if isinstance(value, int):
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    return False


def _check_allowed_keys(args: Mapping[str, Any], allowed: frozenset[str], op: str) -> None:
    extra = sorted(args.keys() - allowed)
    if extra:
        raise _BridgeArgError(f"unexpected arguments for {op}: {', '.join(extra)}")


def _req_str(args: Mapping[str, Any], key: str) -> str:
    if key not in args or not isinstance(args[key], str):
        raise _BridgeArgError(f"{key} must be a string")
    return args[key]


def _opt_str(args: Mapping[str, Any], key: str) -> str | None:
    value = args.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise _BridgeArgError(f"{key} must be a string or null")
    return value


def _opt_str_default(args: Mapping[str, Any], key: str, default: str) -> str:
    value = args.get(key)
    if value is None:
        return default
    if not isinstance(value, str):
        raise _BridgeArgError(f"{key} must be a string")
    return value


def _opt_str_list(args: Mapping[str, Any], key: str) -> list[str] | None:
    value = args.get(key)
    if value is None:
        return None
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise _BridgeArgError(f"{key} must be an array of strings or null")
    return list(value)


def _opt_int(args: Mapping[str, Any], key: str, default: int) -> int:
    value = args.get(key)
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int):
        raise _BridgeArgError(f"{key} must be an integer")
    return value


def _opt_bool(args: Mapping[str, Any], key: str, default: bool) -> bool:
    value = args.get(key)
    if value is None:
        return default
    if not isinstance(value, bool):
        raise _BridgeArgError(f"{key} must be a boolean")
    return value


def _opt_float(args: Mapping[str, Any], key: str, default: float) -> float:
    value = args.get(key)
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _BridgeArgError(f"{key} must be a number")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise _BridgeArgError(f"{key} must be a finite number")
    return numeric


class _MemoryWriteCommonKwargs(TypedDict):
    scope: str | None
    confidence: float
    importance: float
    trust_level: str
    source_event_ids: list[str] | None
    valid_from: str | None
    expires_at: str | None
    valid_to: str | None


def _memory_write_common_kwargs(args: Mapping[str, Any]) -> _MemoryWriteCommonKwargs:
    return {
        "scope": _opt_str(args, "scope"),
        "confidence": _opt_float(args, "confidence", 0.7),
        "importance": _opt_float(args, "importance", 0.5),
        "trust_level": _opt_str_default(args, "trust_level", "agent"),
        "source_event_ids": _opt_str_list(args, "source_event_ids"),
        "valid_from": _opt_str(args, "valid_from"),
        "expires_at": _opt_str(args, "expires_at"),
        "valid_to": _opt_str(args, "valid_to"),
    }


def _dispatch(tools: MemoryTools, op: str, args: Mapping[str, Any]) -> dict[str, Any]:
    if op == "recall":
        _check_allowed_keys(args, _RECALL_KEYS, op)
        return tools.recall(
            query=_req_str(args, "query"),
            scopes=_opt_str_list(args, "scopes"),
            limit=_opt_int(args, "limit", DEFAULT_LIMIT),
            types=_opt_str_list(args, "types"),
        )
    if op == "recall_events":
        _check_allowed_keys(args, _RECALL_EVENTS_KEYS, op)
        return tools.recall_events(
            query=_req_str(args, "query"),
            scopes=_opt_str_list(args, "scopes"),
            include_tools=_opt_bool(args, "include_tools", False),
            since=_opt_str(args, "since"),
            context_window=_opt_int(
                args, "context_window", ranking.EVENT_TEXT_DEFAULT_CONTEXT_WINDOW
            ),
            max_sessions=_opt_int(args, "max_sessions", ranking.EVENT_TEXT_DEFAULT_MAX_SESSIONS),
            max_chars=_opt_int(args, "max_chars", ranking.EVENT_TEXT_DEFAULT_MAX_CHARS),
        )
    if op == "event_context":
        _check_allowed_keys(args, _EVENT_CONTEXT_KEYS, op)
        return tools.event_context(
            event_id=_opt_str(args, "event_id"),
            session_id=_opt_str(args, "session_id"),
            before=_opt_int(args, "before", ranking.EVENT_NEIGHBORS_DEFAULT_BEFORE),
            after=_opt_int(args, "after", ranking.EVENT_NEIGHBORS_DEFAULT_AFTER),
            first=_opt_int(args, "first", ranking.SESSION_EDGES_DEFAULT_FIRST),
            last=_opt_int(args, "last", ranking.SESSION_EDGES_DEFAULT_LAST),
            scopes=_opt_str_list(args, "scopes"),
            include_tools=_opt_bool(args, "include_tools", False),
            max_chars=_opt_int(args, "max_chars", ranking.EVENT_CONTEXT_DEFAULT_MAX_CHARS),
        )
    if op == "remember":
        _check_allowed_keys(args, _REMEMBER_KEYS, op)
        return tools.remember(
            content=_req_str(args, "content"),
            memory_type=_req_str(args, "type"),
            key=_opt_str(args, "key"),
            supersedes=_opt_str(args, "supersedes"),
            **_memory_write_common_kwargs(args),
        )
    if op == "cite":
        _check_allowed_keys(args, _CITE_KEYS, op)
        return tools.cite(
            retrieval_id=_opt_str(args, "retrieval_id"),
            memory_ids=_opt_str_list(args, "memory_ids"),
            context_event_ids=_opt_str_list(args, "context_event_ids"),
            answer_event_id=_opt_str(args, "answer_event_id"),
            answer_source_key=_opt_str(args, "answer_source_key"),
            from_hook=_opt_bool(args, "from_hook", False),
        )
    if op == "review":
        _check_allowed_keys(args, _REVIEW_KEYS, op)
        return tools.review(
            action=_req_str(args, "action"),
            memory_id=_req_str(args, "memory_id"),
            reason=_req_str(args, "reason"),
            related_memory_id=_opt_str(args, "related_memory_id"),
        )
    if op == "relate":
        _check_allowed_keys(args, _RELATE_KEYS, op)
        return tools.relate(
            subject=_req_str(args, "subject"),
            predicate=_req_str(args, "predicate"),
            object=_req_str(args, "object"),
            subject_type=_opt_str(args, "subject_type"),
            object_type=_opt_str(args, "object_type"),
            content=_opt_str(args, "content"),
            **_memory_write_common_kwargs(args),
        )
    if op == "graph":
        _check_allowed_keys(args, _GRAPH_KEYS, op)
        return tools.graph(
            entity=_req_str(args, "entity"),
            hops=_opt_int(args, "hops", 1),
            scopes=_opt_str_list(args, "scopes"),
            limit=_opt_int(args, "limit", DEFAULT_GRAPH_LIMIT),
            types=_opt_str_list(args, "types"),
        )
    if op == "sources":
        _check_allowed_keys(args, _SOURCES_KEYS, op)
        return tools.sources(
            memory_id=_req_str(args, "memory_id"),
            scopes=_opt_str_list(args, "scopes"),
            include_tools=_opt_bool(args, "include_tools", False),
            max_events=_opt_int(args, "max_events", ranking.SOURCES_DEFAULT_MAX_EVENTS),
            max_chars=_opt_int(args, "max_chars", ranking.SOURCES_DEFAULT_MAX_CHARS),
        )
    if op == "status":
        _check_allowed_keys(args, _STATUS_KEYS, op)
        return tools.status()
    if op == "session_context":
        _check_allowed_keys(args, _SESSION_CONTEXT_KEYS, op)
        return tools.session_context(
            scopes=_opt_str_list(args, "scopes"),
            max_items=_opt_int(args, "max_items", ranking.SESSION_START_DEFAULT_MAX_ITEMS),
            max_chars=_opt_int(args, "max_chars", ranking.SESSION_START_DEFAULT_MAX_CHARS),
            types=_opt_str_list(args, "types"),
            workspace_stacks=_opt_str_list(args, "workspace_stacks"),
            include_diagnostics=_opt_bool(args, "include_diagnostics", False),
        )
    if op == "memory_search":
        _check_allowed_keys(args, _MEMORY_SEARCH_KEYS, op)
        return tools.memory_search(
            query=_opt_str_default(args, "query", ""),
            scopes=_opt_str_list(args, "scopes"),
            types=_opt_str_list(args, "types"),
            limit=_opt_int(args, "limit", ranking.OMNI_DEFAULT_LIMIT),
            include_events=_opt_bool(args, "include_events", True),
            include_graph=_opt_bool(args, "include_graph", True),
            include_tools=_opt_bool(args, "include_tools", False),
            since=_opt_str(args, "since"),
            max_chars=_opt_int(args, "max_chars", ranking.OMNI_DEFAULT_MAX_CHARS),
        )
    if op == "prompt_context":
        _check_allowed_keys(args, _PROMPT_CONTEXT_KEYS, op)
        return tools.prompt_context(
            query=_req_str(args, "query"),
            scopes=_opt_str_list(args, "scopes"),
            types=_opt_str_list(args, "types"),
            exclude_memory_ids=_opt_str_list(args, "exclude_memory_ids"),
            min_score=_opt_float(args, "min_score", ranking.PROMPT_AUTO_DEFAULT_MIN_SCORE),
            max_items=_opt_int(args, "max_items", ranking.PROMPT_AUTO_DEFAULT_MAX_ITEMS),
            max_chars=_opt_int(args, "max_chars", ranking.PROMPT_AUTO_DEFAULT_MAX_CHARS),
        )
    if op == "memory_inspect":
        _check_allowed_keys(args, _MEMORY_INSPECT_KEYS, op)
        return tools.memory_inspect(
            memory_id=_opt_str(args, "memory_id"),
            event_id=_opt_str(args, "event_id"),
            session_id=_opt_str(args, "session_id"),
            entity=_opt_str(args, "entity"),
            status=_opt_bool(args, "status", False),
            scopes=_opt_str_list(args, "scopes"),
            include_tools=_opt_bool(args, "include_tools", False),
            before=_opt_int(args, "before", ranking.EVENT_NEIGHBORS_DEFAULT_BEFORE),
            after=_opt_int(args, "after", ranking.EVENT_NEIGHBORS_DEFAULT_AFTER),
            first=_opt_int(args, "first", ranking.SESSION_EDGES_DEFAULT_FIRST),
            last=_opt_int(args, "last", ranking.SESSION_EDGES_DEFAULT_LAST),
            hops=_opt_int(args, "hops", 1),
            limit=_opt_int(args, "limit", DEFAULT_GRAPH_LIMIT),
            types=_opt_str_list(args, "types"),
            max_events=_opt_int(args, "max_events", ranking.SOURCES_DEFAULT_MAX_EVENTS),
            max_chars=_opt_int(args, "max_chars", ranking.EVENT_CONTEXT_DEFAULT_MAX_CHARS),
        )
    if op == "memory_atlas":
        _check_allowed_keys(args, _MEMORY_ATLAS_KEYS, op)
        return tools.memory_atlas(
            scopes=_opt_str_list(args, "scopes"),
            types=_opt_str_list(args, "types"),
            limit=_opt_int(args, "limit", ranking.ATLAS_DEFAULT_LIMIT),
        )
    if op == "memory_write":
        _check_allowed_keys(args, _MEMORY_WRITE_KEYS, op)
        raw_items = args.get("items")
        validated_items: list[dict[str, Any]] | None = None
        if raw_items is not None:
            if not isinstance(raw_items, list):
                raise _BridgeArgError("items must be an array of objects")
            validated_items = [
                _validate_memory_write_item(item, idx) for idx, item in enumerate(raw_items)
            ]
        relation = _opt_relation(args, "relation", "relation")
        return tools.memory_write(
            content=_opt_str(args, "content"),
            memory_type=_opt_str_default(args, "type", "fact"),
            relation=relation,
            key=_opt_str(args, "key"),
            supersedes=_opt_str(args, "supersedes"),
            items=validated_items,
            **_memory_write_common_kwargs(args),
        )
    raise _UnknownOpError(f"unsupported op: {op}")


def _opt_relation(args: Mapping[str, Any], key: str, label: str) -> dict[str, Any] | None:
    value = args.get(key)
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise _BridgeArgError(f"{label} must be an object or null")
    _check_allowed_keys(value, _RELATION_KEYS, label)
    out: dict[str, Any] = {
        "subject": _req_str(value, "subject"),
        "predicate": _req_str(value, "predicate"),
        "object": _req_str(value, "object"),
    }
    subject_type = _opt_str(value, "subject_type")
    object_type = _opt_str(value, "object_type")
    if subject_type is not None:
        out["subject_type"] = subject_type
    if object_type is not None:
        out["object_type"] = object_type
    return out


def _validate_memory_write_item(item: Any, idx: int) -> dict[str, Any]:
    label = f"items[{idx}]"
    if not isinstance(item, Mapping):
        raise _BridgeArgError(f"{label} must be an object")
    _check_allowed_keys(item, _MEMORY_WRITE_ITEM_KEYS, label)
    cleaned: dict[str, Any] = {}
    if "content" in item:
        cleaned["content"] = _opt_str(item, "content")
    if "type" in item and item["type"] is not None:
        cleaned["type"] = _opt_str_default(item, "type", "fact")
    if "key" in item:
        cleaned["key"] = _opt_str(item, "key")
    if "supersedes" in item:
        cleaned["supersedes"] = _opt_str(item, "supersedes")
    if "relation" in item:
        cleaned["relation"] = _opt_relation(item, "relation", f"{label}.relation")
    for k in ("scope", "valid_from", "expires_at", "valid_to"):
        if k in item:
            cleaned[k] = _opt_str(item, k)
    if "trust_level" in item and item["trust_level"] is not None:
        cleaned["trust_level"] = _opt_str_default(item, "trust_level", "agent")
    if "confidence" in item and item["confidence"] is not None:
        cleaned["confidence"] = _opt_float(item, "confidence", 0.7)
    if "importance" in item and item["importance"] is not None:
        cleaned["importance"] = _opt_float(item, "importance", 0.5)
    if "source_event_ids" in item:
        cleaned["source_event_ids"] = _opt_str_list(item, "source_event_ids")
    return cleaned


def _error_response(req_id: Any, code: str, message: str) -> dict[str, Any]:
    return {"id": req_id, "ok": False, "error": {"code": code, "message": message}}


class _ToolsFactory(Protocol):
    def __call__(
        self,
        cfg: Config,
        agent_id: str,
        *,
        harness_session_id: str | None = None,
        project: str | None = None,
        cwd: str | None = None,
        observed: Observed = ...,
    ) -> MemoryTools: ...


class BridgeServer:
    """Stateful NDJSON request handler with an LRU cache of MemoryTools instances."""

    def __init__(
        self,
        cfg: Config,
        agent_id: str,
        *,
        cache_size: int = DEFAULT_CACHE_SIZE,
        stderr: TextIO | None = None,
        extractor: ExtractionQueue | None = None,
        tools_factory: _ToolsFactory = MemoryTools,
    ) -> None:
        self.cfg = cfg
        self.agent_id = resolve_bridge_agent(agent_id)
        self.cache_size = max(1, cache_size)
        self._stderr = stderr
        self._tools_factory = tools_factory
        self._cache: OrderedDict[tuple[str, str | None, str | None], MemoryTools] = OrderedDict()
        self._extractor = extractor or ExtractionQueue(cfg, self.agent_id, stderr=stderr)

    def close(self) -> None:
        self._extractor.close()
        while self._cache:
            _, tools = self._cache.popitem(last=False)
            with contextlib.suppress(Exception):
                tools.close()

    def _tools_for(
        self, harness_session_id: str, project: str | None, cwd: str | None
    ) -> MemoryTools:
        key = (harness_session_id, project, cwd)
        tools = self._cache.get(key)
        if tools is not None:
            self._cache.move_to_end(key)
            return tools
        if len(self._cache) >= self.cache_size:
            _, evicted = self._cache.popitem(last=False)
            with contextlib.suppress(Exception):
                evicted.close()
        tools = self._tools_factory(
            self.cfg,
            self.agent_id,
            harness_session_id=harness_session_id,
            project=project,
            cwd=cwd,
            observed=BRIDGE,
        )
        self._cache[key] = tools
        return tools

    def handle_line(self, raw_line: str) -> dict[str, Any] | None:
        line = raw_line.strip()
        if not line:
            return None
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            return _error_response(None, "invalid_json", f"invalid JSON: {exc}")
        if not isinstance(payload, dict):
            return _error_response(None, "invalid_args", "request must be a JSON object")

        raw_id = payload.get("id")
        req_id = raw_id if _is_valid_id(raw_id) else None
        if "id" not in payload or req_id is None:
            return _error_response(None, "invalid_args", "id must be a string or number")

        op = payload.get("op")
        if not isinstance(op, str) or not op.strip():
            return _error_response(req_id, "invalid_args", "op must be a non-empty string")

        hsid = payload.get("harness_session_id")
        if not isinstance(hsid, str) or not hsid.strip():
            return _error_response(
                req_id, "invalid_args", "harness_session_id must be a non-empty string"
            )

        cwd = payload.get("cwd")
        if cwd is not None and not isinstance(cwd, str):
            return _error_response(req_id, "invalid_args", "cwd must be a string or null")
        cwd_val = cwd if cwd else None

        project = payload.get("project")
        if project is not None and not isinstance(project, str):
            return _error_response(req_id, "invalid_args", "project must be a string or null")
        project_val = project if project else None

        args = payload.get("args")
        if args is None:
            args = {}
        if not isinstance(args, dict):
            return _error_response(req_id, "invalid_args", "args must be an object")

        if op not in SUPPORTED_OPS:
            return _error_response(req_id, "unknown_op", f"unsupported op: {op}")

        try:
            if op == "extract_turn":
                _check_allowed_keys(args, _EXTRACT_TURN_KEYS, op)
                user_text = _req_str(args, "user_text")
                queued = self._extractor.enqueue(
                    ExtractJob(
                        kind="extract_turn",
                        harness_session_id=hsid,
                        project=project_val,
                        cwd=cwd_val,
                        text=user_text,
                        assistant_text=_opt_str(args, "assistant_text"),
                        source_key=_opt_str(args, "source_key"),
                        scope=_opt_str(args, "scope"),
                        force=_opt_bool(args, "force", False),
                    )
                )
                result: dict[str, Any] = {"accepted": True, "queued": queued, "op": op}
            elif op == "checkpoint_compact":
                _check_allowed_keys(args, _CHECKPOINT_COMPACT_KEYS, op)
                summary = _req_str(args, "summary")
                queued = self._extractor.enqueue(
                    ExtractJob(
                        kind="checkpoint_compact",
                        harness_session_id=hsid,
                        project=project_val,
                        cwd=cwd_val,
                        text=summary,
                        source_key=_opt_str(args, "source_key"),
                        scope=_opt_str(args, "scope"),
                        force=_opt_bool(args, "force", False),
                    )
                )
                result = {"accepted": True, "queued": queued, "op": op}
            else:
                tools = self._tools_for(hsid, project_val, cwd_val)
                result = _dispatch(tools, op, args)
        except _BridgeArgError as exc:
            return _error_response(req_id, "invalid_args", str(exc))
        except _UnknownOpError as exc:
            return _error_response(req_id, "unknown_op", str(exc))
        except (ToolError, LifecycleError) as exc:
            return _error_response(req_id, "validation_error", str(exc))
        except Exception as exc:
            err_stream = sys.stderr if self._stderr is None else self._stderr
            with contextlib.suppress(OSError):
                print(f"mem bridge: {type(exc).__name__}: {exc}", file=err_stream, flush=True)
            return _error_response(req_id, "internal_error", f"{type(exc).__name__}: {exc}")
        return {"id": req_id, "ok": True, "result": result}


def run_bridge(
    cfg: Config,
    *,
    agent_id: str | None = None,
    cache_size: int = DEFAULT_CACHE_SIZE,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    effective_agent = resolve_bridge_agent(agent_id)
    in_stream = sys.stdin if stdin is None else stdin
    out_stream = sys.stdout if stdout is None else stdout
    err_stream = sys.stderr if stderr is None else stderr
    server = BridgeServer(cfg, effective_agent, cache_size=cache_size, stderr=err_stream)
    try:
        while True:
            raw_line = in_stream.readline()
            if raw_line == "":
                break
            response = server.handle_line(raw_line)
            if response is None:
                continue
            try:
                out_stream.write(json.dumps(response, ensure_ascii=False) + "\n")
                out_stream.flush()
            except BrokenPipeError:
                break
    finally:
        server.close()
    return 0


def run_context(
    cfg: Config,
    *,
    project: str | None = None,
    cwd: str | None = None,
    scopes: Sequence[str] | None = None,
    workspace_stacks: Sequence[str] | None = None,
    max_items: int = ranking.SESSION_START_DEFAULT_MAX_ITEMS,
    max_chars: int = ranking.SESSION_START_DEFAULT_MAX_CHARS,
    agent_id: str = HUMAN_AGENT,
    harness_session_id: str | None = None,
    as_json: bool = False,
    stdout: TextIO | None = None,
) -> dict[str, Any]:
    out = sys.stdout if stdout is None else stdout
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    effective_session = harness_session_id or f"context-{stamp}"
    tools = MemoryTools(
        cfg,
        agent_id,
        harness_session_id=effective_session,
        project=project,
        cwd=cwd,
        observed=CONTEXT,
    )
    try:
        result = tools.session_context(
            scopes=scopes,
            max_items=max_items,
            max_chars=max_chars,
            workspace_stacks=workspace_stacks,
        )
    finally:
        tools.close()
    if as_json:
        out.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        out.flush()
    elif not result["degraded"] and result["text"]:
        out.write(result["text"] + "\n")
        out.flush()
    return result


def run_context_hook(
    cfg: Config,
    *,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    scopes: Sequence[str] | None = None,
    workspace_stacks: Sequence[str] | None = None,
    max_items: int = ranking.SESSION_START_DEFAULT_MAX_ITEMS,
    max_chars: int = ranking.SESSION_START_DEFAULT_MAX_CHARS,
    agent_id: str = DROID_AGENT_ID,
    deadline: float | None = None,
) -> dict[str, Any] | None:
    """Handle a Droid `SessionStart` hook payload on stdin without failing or blocking.

    Queries `session_start_v1` and prints a bounded block of active memories (with
    `retrieval_id` for citation) ONLY when `hook_event_name == "SessionStart"` and
    `source` starts a new session (`startup` or `clear`). Prints nothing and records no
    retrieval on `resume`, `compact`, any other event/source, or malformed input. Fails
    open (prints nothing, returns None) when the server is unreachable, slow, or errors.
    """
    in_stream = sys.stdin if stdin is None else stdin
    out_stream = sys.stdout if stdout is None else stdout
    try:
        raw = in_stream.read()
    except OSError:
        return None
    if not raw or not raw.strip():
        return None
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    if payload.get("hook_event_name") != "SessionStart":
        return None
    if payload.get("source") not in DROID_NEW_SESSION:
        return None
    hsid = payload.get("session_id")
    if not isinstance(hsid, str) or not hsid.strip():
        return None

    raw_cwd = payload.get("cwd")
    cwd = raw_cwd if isinstance(raw_cwd, str) and raw_cwd else None
    project = project_of(cwd)

    clamped_chars = ranking.clamp_session_max_chars(max_chars)
    query_max_chars = max(
        ranking.SESSION_START_MIN_CHARS, clamped_chars - _HOOK_RETRIEVAL_FOOTER_LEN
    )
    effective_deadline = deadline_from_env() if deadline is None else max(0.0, float(deadline))

    result_box: list[dict[str, Any]] = []

    def work() -> None:
        tools = MemoryTools(
            cfg,
            agent_id,
            harness_session_id=hsid,
            project=project,
            cwd=cwd,
            observed=CONTEXT_HOOK,
        )
        try:
            res = tools.session_context(
                scopes=scopes,
                max_items=max_items,
                max_chars=query_max_chars,
                workspace_stacks=workspace_stacks,
            )
            result_box.append(res)
        except Exception:
            return
        finally:
            with contextlib.suppress(Exception):
                tools.close()

    worker = threading.Thread(target=work, daemon=True)
    worker.start()
    worker.join(effective_deadline)
    if worker.is_alive() or not result_box:
        return None

    result = result_box[0]
    if result.get("degraded"):
        return None
    if not result.get("text"):
        return result

    rendered = str(result["text"])
    retrieval_id = result.get("retrieval_id")
    if isinstance(retrieval_id, str) and retrieval_id:
        footer = f"\nretrieval_id: {retrieval_id}"
        if len(rendered) + len(footer) <= clamped_chars:
            rendered = rendered + footer
    result = {**result, "text": rendered, "char_count": len(rendered), "max_chars": clamped_chars}
    try:
        out_stream.write(rendered + "\n")
        out_stream.flush()
    except OSError:
        return None
    return result
