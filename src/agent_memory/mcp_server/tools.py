"""The memory tools behind mem-mcp. Plain methods, so they can be tested without a transport."""

from __future__ import annotations

import contextlib
import os
import re
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

import duckdb

from ..capture import blobs, identity, ids
from ..capture.attribution import reconcile_answers
from ..capture.pipeline import deliver, make_redactor
from ..capture.record import SessionInfo, parse_ts
from ..capture.redact import Redactor
from ..capture.session import LedgerSession, Observed, UnknownAgent, event_row
from ..capture.spool import Spool
from ..config import Config, ConfigError
from ..db import (
    CONFLICT_RETRIES,
    AgentMemoryError,
    MemoryClient,
    retrying,
    sql_in_list,
    sql_literal,
)
from ..graph import (
    MAX_HOPS,
    EntityMerge,
    Relation,
    RelationListing,
    RelationWalk,
    apply_merge,
    normalize_entity,
)
from ..lifecycle import (
    HUMAN_AGENT,
    REVIEW_ACTIONS,
    LifecycleError,
    LifecyclePlan,
    check_asker,
    check_trust_level,
    is_validation_error,
    maintain_corrections,
    validate_interval,
)
from ..quarantine import format_reason
from ..scopes import (
    STACK_SCOPE_WILDCARD,
    detect_workspace_stacks,
    is_stack_scope,
    normalize_scope,
    normalize_stack_scope,
)
from . import ranking
from .recall import Recalled, Strategy, run_recall

_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
TRUST_LEVELS = ("user", "agent", "tool")
DEFAULT_LIMIT = 8
MAX_LIMIT = 50
DEFAULT_GRAPH_LIMIT = 25
MAX_GRAPH_LIMIT = 100
MCP = Observed("mem-mcp", "mcp", "mem_mcp_v1", ("non_mcp_activity_unobserved",))


_ALLOW_EXTRACTED_USER_TRUST: ContextVar[bool] = ContextVar(
    "_allow_extracted_user_trust", default=False
)


class ToolError(ValueError):
    """Bad arguments from the agent. Translated to the MCP SDK's ToolError in
    `build_server` so callers outside `mem-mcp` do not pay to import `mcp`."""


class MemoryTools:
    def __init__(
        self,
        cfg: Config,
        agent_id: str,
        *,
        harness_session_id: str | None = None,
        project: str | None = None,
        cwd: str | None = None,
        observed: Observed = MCP,
        client_factory: Callable[[Config], MemoryClient] = MemoryClient.from_config,
        conflict_retries: int = CONFLICT_RETRIES,
    ) -> None:
        self.cfg = cfg
        self.agent_id = agent_id
        self.harness_session_id, self.session_link = identity.mcp_harness_session(
            agent_id,
            {"AGENT_MEMORY_SESSION": harness_session_id}
            if harness_session_id is not None
            else os.environ,
        )
        self.own_session = self.session_link == "own"
        effective_cwd = cwd or _cwd()
        self.cwd = effective_cwd
        self.project = (
            project
            or os.environ.get("AGENT_MEMORY_PROJECT")
            or (_dir_name(cwd) if cwd else _cwd_name())
        )
        # How an MCP process found its harness session. A command names its own.
        link = (
            {"own_session": self.own_session, "session_link": self.session_link}
            if observed is MCP
            else None
        )
        self.session = LedgerSession(
            agent_id,
            self.harness_session_id,
            SessionInfo(cwd=effective_cwd, project=self.project, metadata=link),
            observed,
        )
        self.session_id = self.session.session_id
        self._client_factory = client_factory
        self._conflict_retries = conflict_retries
        self._client: MemoryClient | None = None
        self._session_ready = False
        self._redactor: Redactor | None = None
        self._vocab: dict[str, set[str]] = {}
        self._keeps_digits = False

    # Connection and session

    def close(self) -> None:
        try:
            if self._client is not None:
                self._client.close()
        finally:
            self._client = None
            self._session_ready = False

    def _client_or_raise(self) -> MemoryClient:
        if self._client is None:
            self._client = self._client_factory(self.cfg)
            self._vocab = {}
        if not self._session_ready:
            try:
                self.session.open(self._client, self.redactor())
            except UnknownAgent as exc:
                raise ToolError(
                    f"{exc}; set AGENT_MEMORY_AGENT, or --agent at the CLI, to a registered agent"
                ) from None
            self._session_ready = True
            # Also covers CLI graph readers, which obtain a client directly.
            maintain_corrections(self._client)
        return self._client

    def _reset(self) -> None:
        if self._client is not None:
            with contextlib.suppress(duckdb.Error):
                self._client.close()
        self._client = None
        self._session_ready = False

    def _vocabulary(self, client: MemoryClient, table: str, column: str) -> set[str]:
        if table not in self._vocab:
            _, rows = client.query(f"SELECT {column} FROM {table}")
            self._vocab[table] = {str(r[0]) for r in rows}
        return self._vocab[table]

    def redactor(self) -> Redactor:
        if self._redactor is None:
            self._redactor = make_redactor(self.cfg)
        return self._redactor

    def _event(self, client: MemoryClient, kind: str, content: str | None, payload: Any) -> dict:
        content, content_count = self.redactor().value(content)
        payload, payload_count = self.redactor().value(payload)
        return event_row(
            self.cfg.blob_dir,
            self.session_id,
            client.new_ids()[0],
            kind,
            content,
            payload,
            ts=datetime.now(UTC),
            redactions=content_count + payload_count,
        )

    @staticmethod
    def _scopes_allow_stacks(scopes: Sequence[str]) -> bool:
        return (
            "*" in scopes
            or STACK_SCOPE_WILDCARD in scopes
            or any(is_stack_scope(s) for s in scopes)
        )

    def _matched_stacks_for(self, resolved_scopes: Sequence[str]) -> frozenset[str]:
        if not self._scopes_allow_stacks(resolved_scopes):
            return frozenset()
        return frozenset(detect_workspace_stacks(self.cwd))

    def _resolve_workspace_stacks(
        self,
        workspace_stacks: Sequence[str] | None,
        *,
        detected_stacks: Sequence[str] | None = None,
    ) -> list[str]:
        if workspace_stacks is None:
            return (
                list(detected_stacks)
                if detected_stacks is not None
                else detect_workspace_stacks(self.cwd)
            )
        resolved: list[str] = []
        seen: set[str] = set()
        for raw in workspace_stacks:
            try:
                normalized = normalize_stack_scope(raw)
            except ValueError as exc:
                raise ToolError(str(exc)) from None
            if normalized not in seen:
                seen.add(normalized)
                resolved.append(normalized)
        return resolved

    def _normalize_explicit_read_scopes(self, scopes: Sequence[str] | None) -> list[str]:
        if not scopes:
            return []
        normalized: list[str] = []
        for raw in scopes:
            try:
                value = normalize_scope(raw, allow_wildcard=True)
            except ValueError as exc:
                raise ToolError(str(exc)) from None
            if value:
                normalized.append(value)
        return list(dict.fromkeys(normalized))

    def _normalize_write_scope(self, scope: str | None) -> str:
        if scope is not None:
            try:
                normalized = normalize_scope(scope)
            except ValueError as exc:
                raise ToolError(str(exc)) from None
            if normalized:
                return self.redactor().text(normalized)[0]
        return self.redactor().text(self.project or "global")[0]

    def _session_scopes(
        self,
        scopes: Sequence[str] | None,
        workspace_stacks: Sequence[str] | None = None,
        *,
        detected_stacks: Sequence[str] | None = None,
    ) -> list[str]:
        cleaned = self._normalize_explicit_read_scopes(scopes)
        if cleaned and workspace_stacks is not None:
            raise ToolError("cannot specify both scopes and workspace_stacks")
        if cleaned:
            values = cleaned
        else:
            resolved_stacks = self._resolve_workspace_stacks(
                workspace_stacks, detected_stacks=detected_stacks
            )
            values = list(
                dict.fromkeys(
                    [*([self.project] if self.project else []), *resolved_stacks, "global"]
                )
            )
        return [self.redactor().text(value)[0] for value in values]

    def _scopes(self, scopes: Sequence[str] | None) -> list[str]:
        cleaned = self._normalize_explicit_read_scopes(scopes)
        if cleaned:
            values = cleaned
        else:
            values = list(
                dict.fromkeys(
                    ["global", *([self.project] if self.project else []), STACK_SCOPE_WILDCARD]
                )
            )
        return [self.redactor().text(value)[0] for value in values]

    def _event_scopes(self, scopes: Sequence[str] | None) -> list[str]:
        """Default event recall to the caller's project only; other projects require asking."""
        cleaned = [s for s in scopes if s] if scopes else []
        values = cleaned or ([self.project] if self.project else ["global"])
        return [self.redactor().text(value)[0] for value in values]

    def _skipped_stack_diagnostics(
        self,
        resolved_scopes: Sequence[str],
        types: Sequence[str] | None,
    ) -> tuple[int, list[str]]:
        """Aggregate count and distinct names of active stack:* scopes outside resolved_scopes."""
        sql = ranking.skipped_stack_diagnostics_sql(resolved_scopes, types)
        if sql is None:
            return 0, []
        try:
            client = self._client_or_raise()
            _, rows = client.query(sql)
        except (AgentMemoryError, ConfigError, duckdb.Error):
            self._reset()
            return 0, []
        skipped_stacks = [str(r[0]) for r in rows]
        skipped_count = sum(int(r[1]) for r in rows)
        return skipped_count, skipped_stacks

    # Tools

    def memory_atlas(
        self,
        scopes: Sequence[str] | None = None,
        types: Sequence[str] | None = None,
        limit: int = ranking.ATLAS_DEFAULT_LIMIT,
    ) -> dict[str, Any]:
        """Bridge-only audited snapshot of active memories, relations, and scope clusters."""
        resolved_scopes = self._scopes(scopes)
        detected_stacks = detect_workspace_stacks(self.cwd)
        detected_set = set(detected_stacks)
        redacted_types = self.redactor().value(list(types) if types is not None else None)[0]
        clamped_limit = ranking.clamp_atlas_limit(limit)
        strategy = ranking.MemoryAtlas(
            scopes=resolved_scopes,
            types=redacted_types,
            limit=clamped_limit,
            project=self.project,
            detected_stacks=tuple(detected_stacks),
        )
        got = self._recall(strategy, None)
        if got.reason is not None:
            return {
                "degraded": True,
                "reason": got.reason,
                "retrieval_id": None,
                "request_event_id": None,
                "strategy": ranking.MEMORY_ATLAS_STRATEGY,
                "project": self.project,
                "scopes": resolved_scopes,
                "detected_stacks": detected_stacks,
                "clusters": [],
                "memories": [],
                "relations": [],
                "total_memories": 0,
                "total_relations": 0,
                "limit": clamped_limit,
            }

        memories: list[dict[str, Any]] = []
        relations: list[dict[str, Any]] = []
        cluster_mem_counts: dict[str, int] = {}
        cluster_rel_counts: dict[str, int] = {}
        cluster_entities: dict[str, set[str]] = {}

        for item in got.all_items:
            scope = item["scope"]
            is_relation = bool(item.get("is_relation", False))
            cluster_mem_counts[scope] = cluster_mem_counts.get(scope, 0) + 1
            cluster_rel_counts.setdefault(scope, 0)
            cluster_entities.setdefault(scope, set())

            memories.append(
                {
                    "memory_id": item["memory_id"],
                    "type": item["type"],
                    "key": item["key"],
                    "content": item["content"],
                    "scope": scope,
                    "confidence": item["confidence"],
                    "importance": item["importance"],
                    "trust_level": item["trust_level"],
                    "created_at": item["created_at"],
                    "is_relation": is_relation,
                }
            )

            rel = item.get("relation")
            if isinstance(rel, dict):
                cluster_rel_counts[scope] = cluster_rel_counts.get(scope, 0) + 1
                cluster_entities[scope].add(rel["subject_norm"])
                cluster_entities[scope].add(rel["object_norm"])
                relations.append(
                    {
                        "memory_id": item["memory_id"],
                        "subject": rel["subject"],
                        "subject_norm": rel["subject_norm"],
                        "subject_type": rel["subject_type"],
                        "predicate": rel["predicate"],
                        "object": rel["object"],
                        "object_norm": rel["object_norm"],
                        "object_type": rel["object_type"],
                        "aliases": rel["aliases"],
                        "triple": rel["triple"],
                        "content": item["content"],
                        "scope": scope,
                        "confidence": item["confidence"],
                        "importance": item["importance"],
                        "created_at": item["created_at"],
                    }
                )

        def cluster_tier(scope_name: str) -> tuple[int, str]:
            if self.project is not None and scope_name == self.project:
                return (0, scope_name)
            if scope_name in detected_set:
                return (1, scope_name)
            if scope_name == "global":
                return (2, scope_name)
            if is_stack_scope(scope_name):
                return (3, scope_name)
            return (4, scope_name)

        def cluster_kind(scope_name: str) -> str:
            if self.project is not None and scope_name == self.project:
                return "project"
            if is_stack_scope(scope_name):
                return "stack"
            if scope_name == "global":
                return "global"
            return "other"

        clusters = [
            {
                "scope": scope_name,
                "kind": cluster_kind(scope_name),
                "detected": scope_name in detected_set,
                "memory_count": cluster_mem_counts[scope_name],
                "relation_count": cluster_rel_counts[scope_name],
                "entity_count": len(cluster_entities[scope_name]),
            }
            for scope_name in sorted(cluster_mem_counts, key=cluster_tier)
        ]

        return {
            "degraded": False,
            "retrieval_id": got.retrieval_id,
            "request_event_id": got.request_event_id,
            "strategy": got.strategy,
            "project": self.project,
            "scopes": resolved_scopes,
            "detected_stacks": detected_stacks,
            "clusters": clusters,
            "memories": memories,
            "relations": relations,
            "total_memories": len(memories),
            "total_relations": len(relations),
            "limit": clamped_limit,
        }

    def session_context(
        self,
        scopes: Sequence[str] | None = None,
        max_items: int = ranking.SESSION_START_DEFAULT_MAX_ITEMS,
        max_chars: int = ranking.SESSION_START_DEFAULT_MAX_CHARS,
        types: Sequence[str] | None = None,
        workspace_stacks: Sequence[str] | None = None,
        include_diagnostics: bool = False,
    ) -> dict[str, Any]:
        clamped_items = ranking.clamp_session_max_items(max_items)
        clamped_chars = ranking.clamp_session_max_chars(max_chars)
        detected_stacks = detect_workspace_stacks(self.cwd)
        resolved_scopes = self._session_scopes(
            scopes, workspace_stacks=workspace_stacks, detected_stacks=detected_stacks
        )
        redacted_types = self.redactor().value(list(types) if types is not None else None)[0]
        strategy = ranking.SessionStart(
            scopes=resolved_scopes,
            types=redacted_types,
            max_items=clamped_items,
            max_chars=clamped_chars,
        )
        got = self._recall(strategy, None)
        if got.reason is not None:
            return {
                "degraded": True,
                "reason": got.reason,
                "retrieval_id": None,
                "request_event_id": None,
                "strategy": ranking.SESSION_START_STRATEGY,
                "scopes": resolved_scopes,
                "detected_stacks": detected_stacks,
                "text": "",
                "items": [],
                "shown_count": 0,
                "not_shown_count": 0,
                "char_count": 0,
                "max_chars": clamped_chars,
            }
        text, _ = ranking.format_session_context(
            got.items, max_items=clamped_items, max_chars=clamped_chars
        )
        out: dict[str, Any] = {
            "degraded": False,
            "retrieval_id": got.retrieval_id,
            "request_event_id": got.request_event_id,
            "strategy": got.strategy,
            "scopes": resolved_scopes,
            "detected_stacks": detected_stacks,
            "text": text,
            "items": got.items,
            "shown_count": len(got.items),
            "not_shown_count": got.not_shown,
            "char_count": len(text),
            "max_chars": clamped_chars,
        }
        if include_diagnostics:
            skipped_count, skipped_stacks = self._skipped_stack_diagnostics(
                resolved_scopes, redacted_types
            )
            out["skipped_stack_count"] = skipped_count
            out["skipped_stacks"] = skipped_stacks
        return out

    def memory_search(
        self,
        query: str,
        scopes: Sequence[str] | None = None,
        types: Sequence[str] | None = None,
        limit: int = ranking.OMNI_DEFAULT_LIMIT,
        include_events: bool = True,
        include_graph: bool = True,
        include_tools: bool = False,
        since: str | None = None,
        max_chars: int = ranking.OMNI_DEFAULT_MAX_CHARS,
    ) -> dict[str, Any]:
        raw_query = (query or "").strip()
        redacted_query = self.redactor().text(raw_query)[0] if raw_query else ""
        normalized = ranking.normalize_query(redacted_query)
        sig_terms = tuple(ranking._significant_terms(redacted_query))
        entity_norms = tuple(ranking.extract_entity_candidates(redacted_query))
        has_query = bool(normalized or sig_terms)
        mem_scopes = self._scopes(scopes) if has_query else self._session_scopes(scopes)
        ev_scopes = self._event_scopes(scopes)
        matched_stacks = self._matched_stacks_for(mem_scopes) if has_query else frozenset()
        redacted_types = self.redactor().value(list(types) if types is not None else None)[0]
        since_dt = _ts(since)
        since_iso = since_dt.astimezone(UTC).isoformat() if since_dt is not None else None
        clamped_limit = ranking.clamp_omni_limit(limit)
        clamped_chars = ranking.clamp_omni_max_chars(max_chars)

        strategy = ranking.OmniSearch(
            query=redacted_query,
            normalized=normalized,
            sig_terms=sig_terms,
            entity_norms=entity_norms,
            scopes=mem_scopes,
            event_scopes=ev_scopes,
            types=redacted_types,
            limit=clamped_limit,
            include_events=include_events,
            include_graph=include_graph,
            include_tools=include_tools,
            since=since_iso,
            max_chars=clamped_chars,
            matched_stacks=matched_stacks,
        )
        got = self._recall(strategy, raw_query or None)
        if got.reason is not None:
            return {
                "degraded": True,
                "reason": got.reason,
                "retrieval_id": None,
                "request_event_id": None,
                "strategy": ranking.OMNI_RECALL_STRATEGY,
                "scopes": mem_scopes,
                "event_scopes": ev_scopes,
                "memories": [],
                "graph": [],
                "events": [],
                "returned_memories": 0,
                "returned_graph": 0,
                "returned_events": 0,
                "truncated": False,
                "char_count": 0,
                "max_chars": clamped_chars,
            }

        memories: list[dict[str, Any]] = []
        graph: list[dict[str, Any]] = []
        events: list[dict[str, Any]] = []
        char_count = 0
        any_clipped = False
        for item in got.items:
            leg = item.get("leg")
            clean = {k: v for k, v in item.items() if k != "leg"}
            if leg == "graph":
                graph.append(clean)
                char_count += len(str(clean.get("triple") or clean.get("content") or ""))
            elif leg == "event":
                events.append(clean)
                char_count += len(str(clean.get("content") or ""))
                if clean.get("truncated"):
                    any_clipped = True
            else:
                memories.append(clean)
                char_count += len(str(clean.get("content") or ""))

        return {
            "degraded": False,
            "retrieval_id": got.retrieval_id,
            "request_event_id": got.request_event_id,
            "strategy": got.strategy,
            "scopes": mem_scopes,
            "event_scopes": ev_scopes,
            "candidates": got.candidates,
            "memories": memories,
            "graph": graph,
            "events": events,
            "returned_memories": len(memories),
            "returned_graph": len(graph),
            "returned_events": len(events),
            "not_shown_count": got.not_shown,
            "truncated": got.not_shown > 0 or any_clipped,
            "char_count": char_count,
            "max_chars": clamped_chars,
            "hint": (
                "Cite memories with [[mem:<id>]] or past events with [[ev:<id>]] "
                "(full UUID or trailing 8 chars), or pass retrieval_id to cite."
            ),
        }

    def prompt_context(
        self,
        query: str,
        scopes: Sequence[str] | None = None,
        types: Sequence[str] | None = None,
        exclude_memory_ids: Sequence[str] | None = None,
        min_score: float = ranking.PROMPT_AUTO_DEFAULT_MIN_SCORE,
        max_items: int = ranking.PROMPT_AUTO_DEFAULT_MAX_ITEMS,
        max_chars: int = ranking.PROMPT_AUTO_DEFAULT_MAX_CHARS,
    ) -> dict[str, Any]:
        raw_query = (query or "").strip()
        if float(min_score) < 0:
            raise ToolError("min_score must be non-negative")
        excluded = tuple(_uuid(mid, "exclude_memory_ids") for mid in (exclude_memory_ids or []))
        clamped_items = ranking.clamp_prompt_auto_max_items(max_items)
        clamped_chars = ranking.clamp_prompt_auto_max_chars(max_chars)
        resolved_scopes = self._scopes(scopes)
        redacted_query = self.redactor().text(raw_query)[0] if raw_query else ""
        redacted_types = self.redactor().value(list(types) if types is not None else None)[0]
        normalized = ranking.normalize_query(redacted_query)
        sig_terms = tuple(ranking._significant_terms(redacted_query))
        entity_norms = tuple(ranking.extract_entity_candidates(redacted_query))

        strategy = ranking.PromptAutoRecall(
            query=redacted_query,
            normalized=normalized,
            sig_terms=sig_terms,
            entity_norms=entity_norms,
            scopes=resolved_scopes,
            types=redacted_types,
            exclude_memory_ids=excluded,
            min_score=float(min_score),
            max_items=clamped_items,
            max_chars=clamped_chars,
            matched_stacks=self._matched_stacks_for(resolved_scopes),
        )
        got = self._recall(strategy, raw_query or None)
        if got.reason is not None:
            return {
                "degraded": True,
                "reason": got.reason,
                "retrieval_id": None,
                "request_event_id": None,
                "strategy": ranking.PROMPT_AUTO_STRATEGY,
                "text": "",
                "items": [],
                "shown_count": 0,
                "not_shown_count": 0,
                "char_count": 0,
                "max_chars": clamped_chars,
            }

        clean_items = [{k: v for k, v in item.items() if k != "leg"} for item in got.items]
        text, _ = ranking.format_prompt_context(
            clean_items, max_items=clamped_items, max_chars=clamped_chars
        )
        return {
            "degraded": False,
            "retrieval_id": got.retrieval_id,
            "request_event_id": got.request_event_id,
            "strategy": got.strategy,
            "text": text,
            "items": clean_items,
            "shown_count": len(clean_items),
            "not_shown_count": got.not_shown,
            "char_count": len(text),
            "max_chars": clamped_chars,
        }

    def memory_inspect(
        self,
        *,
        memory_id: str | None = None,
        event_id: str | None = None,
        session_id: str | None = None,
        entity: str | None = None,
        status: bool = False,
        scopes: Sequence[str] | None = None,
        include_tools: bool = False,
        before: int = ranking.EVENT_NEIGHBORS_DEFAULT_BEFORE,
        after: int = ranking.EVENT_NEIGHBORS_DEFAULT_AFTER,
        first: int = ranking.SESSION_EDGES_DEFAULT_FIRST,
        last: int = ranking.SESSION_EDGES_DEFAULT_LAST,
        hops: int = 1,
        limit: int = DEFAULT_GRAPH_LIMIT,
        types: Sequence[str] | None = None,
        max_events: int = ranking.SOURCES_DEFAULT_MAX_EVENTS,
        max_chars: int = ranking.EVENT_CONTEXT_DEFAULT_MAX_CHARS,
    ) -> dict[str, Any]:
        targets = [
            name
            for name, val in (
                ("memory_id", memory_id),
                ("event_id", event_id),
                ("session_id", session_id),
                ("entity", entity),
            )
            if val is not None and val.strip() != ""
        ]
        if len(targets) > 1 or (status and targets):
            raise ToolError(
                "pass at most one of memory_id, event_id, session_id, entity, or status=True"
            )
        if memory_id is not None and memory_id.strip() != "":
            res = self.sources(
                memory_id=memory_id,
                scopes=scopes,
                include_tools=include_tools,
                max_events=max_events,
                max_chars=max_chars,
            )
            return {**res, "mode": "memory_sources"}
        if event_id is not None and event_id.strip() != "":
            return self.event_context(
                event_id=event_id,
                before=before,
                after=after,
                scopes=scopes,
                include_tools=include_tools,
                max_chars=max_chars,
            )
        if session_id is not None and session_id.strip() != "":
            return self.event_context(
                session_id=session_id,
                first=first,
                last=last,
                scopes=scopes,
                include_tools=include_tools,
                max_chars=max_chars,
            )
        if entity is not None and entity.strip() != "":
            res = self.graph(
                entity=entity,
                hops=hops,
                scopes=scopes,
                limit=limit,
                types=types,
            )
            return {**res, "mode": "graph"}
        return {**self.status(), "mode": "status"}

    def _memory_write_one(
        self,
        *,
        content: str | None = None,
        memory_type: str = "fact",
        relation: Mapping[str, Any] | None = None,
        scope: str | None = None,
        key: str | None = None,
        confidence: float = 0.7,
        importance: float = 0.5,
        trust_level: str = "agent",
        supersedes: str | None = None,
        source_event_ids: Sequence[str] | None = None,
        valid_from: str | None = None,
        expires_at: str | None = None,
        valid_to: str | None = None,
    ) -> dict[str, Any]:
        if relation is not None:
            if not isinstance(relation, Mapping):
                raise ToolError("relation must be an object with subject, predicate, and object")
            subject = relation.get("subject")
            predicate = relation.get("predicate")
            obj = relation.get("object")
            if not all(isinstance(v, str) and v.strip() for v in (subject, predicate, obj)):
                raise ToolError("relation requires non-empty string subject, predicate, and object")
            subject_type = relation.get("subject_type")
            object_type = relation.get("object_type")
            if subject_type is not None and not isinstance(subject_type, str):
                raise ToolError("relation.subject_type must be a string")
            if object_type is not None and not isinstance(object_type, str):
                raise ToolError("relation.object_type must be a string")
            return self.relate(
                subject=str(subject),
                predicate=str(predicate),
                object=str(obj),
                subject_type=subject_type,
                object_type=object_type,
                content=content,
                scope=scope,
                confidence=confidence,
                importance=importance,
                trust_level=trust_level,
                source_event_ids=source_event_ids,
                valid_from=valid_from,
                expires_at=expires_at,
                valid_to=valid_to,
            )
        if content is None or not content.strip():
            raise ToolError("content or relation is required")
        return self.remember(
            content=content,
            memory_type=memory_type or "fact",
            scope=scope,
            key=key,
            confidence=confidence,
            importance=importance,
            trust_level=trust_level,
            supersedes=supersedes,
            source_event_ids=source_event_ids,
            valid_from=valid_from,
            expires_at=expires_at,
            valid_to=valid_to,
        )

    def _write_extracted_memory(
        self,
        *,
        content: str | None = None,
        memory_type: str = "fact",
        relation: Mapping[str, Any] | None = None,
        scope: str | None = None,
        key: str | None = None,
        confidence: float = 0.7,
        importance: float = 0.5,
        trust_level: str = "agent",
        source_event_ids: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Internal write seam for capture/extract.py explicit-user cue extractions."""
        token = _ALLOW_EXTRACTED_USER_TRUST.set(trust_level == "user")
        try:
            return self._memory_write_one(
                content=content,
                memory_type=memory_type,
                relation=relation,
                scope=scope,
                key=key,
                confidence=confidence,
                importance=importance,
                trust_level=trust_level,
                source_event_ids=source_event_ids,
            )
        finally:
            _ALLOW_EXTRACTED_USER_TRUST.reset(token)

    def memory_write(
        self,
        *,
        content: str | None = None,
        memory_type: str = "fact",
        relation: Mapping[str, Any] | None = None,
        scope: str | None = None,
        key: str | None = None,
        confidence: float = 0.7,
        importance: float = 0.5,
        trust_level: str = "agent",
        supersedes: str | None = None,
        source_event_ids: Sequence[str] | None = None,
        valid_from: str | None = None,
        expires_at: str | None = None,
        valid_to: str | None = None,
        items: Sequence[Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        if items is not None:
            if content is not None or relation is not None:
                raise ToolError("pass either items or top-level content/relation, not both")
            if not isinstance(items, Sequence) or isinstance(items, (str, bytes)) or not items:
                raise ToolError("items must be a non-empty list of memory objects")
            if len(items) > 20:
                raise ToolError("items supports at most 20 entries per batch")
            results: list[dict[str, Any]] = []
            for idx, entry in enumerate(items):
                if not isinstance(entry, Mapping):
                    raise ToolError(f"items[{idx}] must be an object")
                item_type = entry.get("type", memory_type or "fact")
                if not isinstance(item_type, str):
                    raise ToolError(f"items[{idx}].type must be a string")
                results.append(
                    self._memory_write_one(
                        content=entry.get("content"),
                        memory_type=item_type,
                        relation=entry.get("relation"),
                        scope=entry.get("scope", scope),
                        key=entry.get("key"),
                        confidence=float(entry.get("confidence", confidence)),
                        importance=float(entry.get("importance", importance)),
                        trust_level=str(entry.get("trust_level", trust_level)),
                        supersedes=entry.get("supersedes"),
                        source_event_ids=entry.get("source_event_ids", source_event_ids),
                        valid_from=entry.get("valid_from", valid_from),
                        expires_at=entry.get("expires_at", expires_at),
                        valid_to=entry.get("valid_to", valid_to),
                    )
                )
            return {
                "batch": True,
                "results": results,
                "written": sum(
                    1 for r in results if not r.get("queued") and not r.get("deduplicated")
                ),
                "deduplicated": sum(1 for r in results if r.get("deduplicated")),
                "queued": sum(1 for r in results if r.get("queued")),
            }
        return self._memory_write_one(
            content=content,
            memory_type=memory_type,
            relation=relation,
            scope=scope,
            key=key,
            confidence=confidence,
            importance=importance,
            trust_level=trust_level,
            supersedes=supersedes,
            source_event_ids=source_event_ids,
            valid_from=valid_from,
            expires_at=expires_at,
            valid_to=valid_to,
        )

    def recall(
        self,
        query: str,
        scopes: Sequence[str] | None = None,
        limit: int = DEFAULT_LIMIT,
        types: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        limit = max(1, min(limit, MAX_LIMIT))
        scopes = self._scopes(scopes)
        asked = query
        query = self.redactor().text(query or "")[0]
        types = self.redactor().value(list(types) if types is not None else None)[0]
        got = self._recall(
            ranking.for_query(
                query,
                scopes,
                types,
                limit,
                matched_stacks=self._matched_stacks_for(scopes),
            ),
            asked,
        )
        if got.reason is not None:
            return {"degraded": True, "reason": got.reason, "retrieval_id": None, "items": []}
        return {
            "degraded": False,
            "retrieval_id": got.retrieval_id,
            "request_event_id": got.request_event_id,
            "strategy": got.strategy,
            "candidates": got.candidates,
            "items": got.items,
            "hint": "Pass retrieval_id (and the memory_ids you relied on) to cite when you answer.",
        }

    def recall_events(
        self,
        query: str,
        scopes: Sequence[str] | None = None,
        include_tools: bool = False,
        since: str | None = None,
        context_window: int = ranking.EVENT_TEXT_DEFAULT_CONTEXT_WINDOW,
        max_sessions: int = ranking.EVENT_TEXT_DEFAULT_MAX_SESSIONS,
        max_chars: int = ranking.EVENT_TEXT_DEFAULT_MAX_CHARS,
    ) -> dict[str, Any]:
        raw_query = (query or "").strip()
        if not raw_query:
            raise ToolError("query is required")
        redacted_query = self.redactor().text(raw_query)[0]
        terms = ranking.extract_event_terms(redacted_query)
        if not terms:
            raise ToolError("query must contain searchable text")
        since_dt = _ts(since)
        since_iso = since_dt.astimezone(UTC).isoformat() if since_dt is not None else None
        resolved_scopes = self._event_scopes(scopes)
        clamped_window = ranking.clamp_event_context_window(context_window)
        clamped_sessions = ranking.clamp_event_max_sessions(max_sessions)
        clamped_chars = ranking.clamp_event_max_chars(max_chars)
        strategy = ranking.EventTextMatch(
            query=redacted_query,
            terms=tuple(terms),
            scopes=resolved_scopes,
            include_tools=include_tools,
            since=since_iso,
            context_window=clamped_window,
            max_sessions=clamped_sessions,
            max_chars=clamped_chars,
        )
        got = self._recall(strategy, raw_query)
        if got.reason is not None:
            return {
                "degraded": True,
                "reason": got.reason,
                "retrieval_id": None,
                "request_event_id": None,
                "strategy": ranking.EVENT_TEXT_STRATEGY,
                "scopes": resolved_scopes,
                "sessions": [],
                "returned_events": 0,
                "truncated": False,
            }

        sessions: list[dict[str, Any]] = []
        events_by_session: dict[str, list[dict[str, Any]]] = {}
        char_count = 0
        quarantined_events = 0
        any_clipped = False
        _session_meta_keys = {
            "session_title",
            "session_started_at",
            "best_event_id",
            "session_match_score",
            "session_match_count",
        }
        for item in got.items:
            sid = str(item["session_id"])
            session_events = events_by_session.get(sid)
            if session_events is None:
                session_events = []
                events_by_session[sid] = session_events
                sessions.append(
                    {
                        "session_id": sid,
                        "project": item.get("project"),
                        "agent_id": item.get("agent_id"),
                        "title": item.get("session_title"),
                        "started_at": item.get("session_started_at"),
                        "best_event_id": item.get("best_event_id"),
                        "match_score": item.get("session_match_score"),
                        "match_count": item.get("session_match_count"),
                        "events": session_events,
                    }
                )
            ev = {k: v for k, v in item.items() if k not in _session_meta_keys}
            session_events.append(ev)
            char_count += len(str(ev.get("content") or ""))
            if ev.get("quarantined"):
                quarantined_events += 1
            if ev.get("truncated"):
                any_clipped = True

        truncated = any_clipped or len(got.items) < got.candidates
        return {
            "degraded": False,
            "retrieval_id": got.retrieval_id,
            "request_event_id": got.request_event_id,
            "strategy": got.strategy,
            "scopes": resolved_scopes,
            "candidates": got.candidates,
            "returned_events": len(got.items),
            "sessions": sessions,
            "truncated": truncated,
            "quarantined_events": quarantined_events,
            "char_count": char_count,
            "max_chars": clamped_chars,
            "hint": (
                "Pass retrieval_id (and context_event_ids for the events you relied on) "
                "to cite when you answer."
            ),
        }

    def event_context(
        self,
        event_id: str | None = None,
        session_id: str | None = None,
        before: int = ranking.EVENT_NEIGHBORS_DEFAULT_BEFORE,
        after: int = ranking.EVENT_NEIGHBORS_DEFAULT_AFTER,
        first: int = ranking.SESSION_EDGES_DEFAULT_FIRST,
        last: int = ranking.SESSION_EDGES_DEFAULT_LAST,
        scopes: Sequence[str] | None = None,
        include_tools: bool = False,
        max_chars: int = ranking.EVENT_CONTEXT_DEFAULT_MAX_CHARS,
    ) -> dict[str, Any]:
        has_event = bool(event_id and event_id.strip())
        has_session = bool(session_id and session_id.strip())
        if has_event == has_session:
            if has_event:
                raise ToolError("pass either event_id or session_id, not both")
            raise ToolError("event_id or session_id is required")

        resolved_scopes = self._event_scopes(scopes)
        clamped_chars = ranking.clamp_event_context_max_chars(max_chars)
        strategy: Strategy

        if has_event:
            assert event_id is not None
            norm_event_id = _uuid(event_id, "event_id")
            if before < 0 or after < 0:
                raise ToolError("before and after must be non-negative")
            clamped_before = ranking.clamp_event_neighbors_count(before)
            clamped_after = ranking.clamp_event_neighbors_count(after)
            mode = "neighbors"
            strategy = ranking.EventNeighbors(
                event_id=norm_event_id,
                scopes=resolved_scopes,
                include_tools=include_tools,
                before=clamped_before,
                after=clamped_after,
                max_chars=clamped_chars,
            )
            asked = norm_event_id
            got = self._recall(strategy, asked)
            if got.reason is not None:
                return {
                    "degraded": True,
                    "reason": got.reason,
                    "retrieval_id": None,
                    "request_event_id": None,
                    "strategy": ranking.EVENT_NEIGHBORS_STRATEGY,
                    "mode": mode,
                    "scopes": resolved_scopes,
                    "found": False,
                    "event_id": norm_event_id,
                    "session_id": None,
                    "events": [],
                    "returned_events": 0,
                    "truncated": False,
                }
            meta_keys = {
                "session_title",
                "session_started_at",
                "anchor_event_id",
                "total_before",
                "total_after",
            }
            events, meta, char_count, quarantined_events, any_clipped = (
                self._extract_event_context_items(got.items, meta_keys)
            )
            total_before = int(meta.get("total_before") or 0)
            total_after = int(meta.get("total_after") or 0)
            returned_before = sum(1 for ev in events if int(ev.get("offset_from_anchor", 0)) < 0)
            returned_after = sum(1 for ev in events if int(ev.get("offset_from_anchor", 0)) > 0)
            has_more_before = total_before > returned_before
            has_more_after = total_after > returned_after
            bounds_cut = (before > clamped_before and total_before > clamped_before) or (
                after > clamped_after and total_after > clamped_after
            )
            truncated = any_clipped or len(events) < got.candidates or bounds_cut
            found = bool(events)
            return {
                "degraded": False,
                "retrieval_id": got.retrieval_id,
                "request_event_id": got.request_event_id,
                "strategy": got.strategy,
                "mode": mode,
                "scopes": resolved_scopes,
                "found": found,
                "event_id": norm_event_id,
                "session_id": meta.get("session_id"),
                "project": meta.get("project"),
                "agent_id": meta.get("agent_id"),
                "title": meta.get("session_title"),
                "started_at": meta.get("session_started_at"),
                "before": clamped_before,
                "after": clamped_after,
                "has_more_before": has_more_before,
                "has_more_after": has_more_after,
                "candidates": got.candidates,
                "returned_events": len(events),
                "events": events,
                "truncated": truncated,
                "quarantined_events": quarantined_events,
                "char_count": char_count,
                "max_chars": clamped_chars,
                "hint": (
                    "Pass retrieval_id (and context_event_ids for the events you relied on) "
                    "to cite when you answer."
                    if found
                    else "Event was not found as eligible in the requested scopes."
                ),
            }

        assert session_id is not None
        norm_session_id = _uuid(session_id, "session_id")
        if first < 0 or last < 0:
            raise ToolError("first and last must be non-negative")
        if first == 0 and last == 0:
            raise ToolError("at least one of first or last must be positive")
        clamped_first = ranking.clamp_session_edges_count(first)
        clamped_last = ranking.clamp_session_edges_count(last)
        mode = "session_edges"
        strategy = ranking.SessionEdges(
            session_id=norm_session_id,
            scopes=resolved_scopes,
            include_tools=include_tools,
            first=clamped_first,
            last=clamped_last,
            max_chars=clamped_chars,
        )
        got = self._recall(strategy, norm_session_id)
        if got.reason is not None:
            return {
                "degraded": True,
                "reason": got.reason,
                "retrieval_id": None,
                "request_event_id": None,
                "strategy": ranking.SESSION_EDGES_STRATEGY,
                "mode": mode,
                "scopes": resolved_scopes,
                "found": False,
                "event_id": None,
                "session_id": norm_session_id,
                "events": [],
                "returned_events": 0,
                "truncated": False,
            }
        meta_keys = {
            "session_title",
            "session_started_at",
            "total_events",
        }
        events, meta, char_count, quarantined_events, any_clipped = (
            self._extract_event_context_items(got.items, meta_keys)
        )
        total_events = int(meta.get("total_events") or 0)
        omitted_middle_events = max(0, total_events - got.candidates)
        requested_total = min(total_events, first + last)
        bounds_cut = (first > clamped_first or last > clamped_last) and (
            got.candidates < requested_total
        )
        truncated = any_clipped or len(events) < got.candidates or bounds_cut
        found = bool(events)
        return {
            "degraded": False,
            "retrieval_id": got.retrieval_id,
            "request_event_id": got.request_event_id,
            "strategy": got.strategy,
            "mode": mode,
            "scopes": resolved_scopes,
            "found": found,
            "event_id": None,
            "session_id": norm_session_id,
            "project": meta.get("project"),
            "agent_id": meta.get("agent_id"),
            "title": meta.get("session_title"),
            "started_at": meta.get("session_started_at"),
            "first": clamped_first,
            "last": clamped_last,
            "total_events": total_events,
            "omitted_middle_events": omitted_middle_events,
            "candidates": got.candidates,
            "returned_events": len(events),
            "events": events,
            "truncated": truncated,
            "quarantined_events": quarantined_events,
            "char_count": char_count,
            "max_chars": clamped_chars,
            "hint": (
                "Pass retrieval_id (and context_event_ids for the events you relied on) "
                "to cite when you answer."
                if found
                else "Session was not found with eligible events in the requested scopes."
            ),
        }

    @staticmethod
    def _extract_event_context_items(
        items: Sequence[dict[str, Any]],
        meta_keys: set[str],
    ) -> tuple[list[dict[str, Any]], dict[str, Any], int, int, bool]:
        events: list[dict[str, Any]] = []
        meta: dict[str, Any] = {}
        char_count = 0
        quarantined_events = 0
        any_clipped = False
        for item in items:
            if not meta:
                meta = {
                    "session_id": item.get("session_id"),
                    "project": item.get("project"),
                    "agent_id": item.get("agent_id"),
                    **{k: item.get(k) for k in meta_keys},
                }
            ev = {k: v for k, v in item.items() if k not in meta_keys}
            events.append(ev)
            char_count += len(str(ev.get("content") or ""))
            if ev.get("quarantined"):
                quarantined_events += 1
            if ev.get("truncated"):
                any_clipped = True
        return events, meta, char_count, quarantined_events, any_clipped

    def sources(
        self,
        memory_id: str,
        scopes: Sequence[str] | None = None,
        include_tools: bool = False,
        max_events: int = ranking.SOURCES_DEFAULT_MAX_EVENTS,
        max_chars: int = ranking.SOURCES_DEFAULT_MAX_CHARS,
    ) -> dict[str, Any]:
        memory_id = _uuid(memory_id, "memory_id")
        resolved_scopes = self._scopes(scopes)
        clamped_events = ranking.clamp_sources_max_events(max_events)
        clamped_chars = ranking.clamp_sources_max_chars(max_chars)
        strategy = ranking.MemorySources(
            memory_id=memory_id,
            scopes=resolved_scopes,
            include_tools=include_tools,
            max_events=clamped_events,
            max_chars=clamped_chars,
        )
        got = self._recall(strategy, memory_id)
        if got.reason is not None:
            return {
                "degraded": True,
                "reason": got.reason,
                "retrieval_id": None,
                "request_event_id": None,
                "strategy": ranking.MEMORY_SOURCES_STRATEGY,
                "memory_id": memory_id,
                "found": False,
                "events": [],
                "truncated": False,
            }
        if not got.items:
            return {
                "degraded": False,
                "retrieval_id": got.retrieval_id,
                "request_event_id": got.request_event_id,
                "strategy": got.strategy,
                "memory_id": memory_id,
                "found": False,
                "events": [],
                "truncated": False,
                "total_linked_events": 0,
                "eligible_events": 0,
                "returned_events": 0,
                "omitted_tool_events": 0,
                "omitted_scope_events": 0,
                "omitted_other_events": 0,
                "quarantined_events": 0,
                "char_count": 0,
                "max_chars": clamped_chars,
                "max_events": clamped_events,
                "hint": "Memory was not found as active in the requested scopes.",
            }
        item = got.items[0]
        return {
            "degraded": False,
            "retrieval_id": got.retrieval_id,
            "request_event_id": got.request_event_id,
            "strategy": got.strategy,
            "memory_id": memory_id,
            "found": True,
            "events": item["events"],
            "truncated": item["truncated"],
            "total_linked_events": item["total_linked_events"],
            "eligible_events": item["eligible_events"],
            "returned_events": item["returned_events"],
            "omitted_tool_events": item["omitted_tool_events"],
            "omitted_scope_events": item["omitted_scope_events"],
            "omitted_other_events": item["omitted_other_events"],
            "quarantined_events": item["quarantined_events"],
            "char_count": item["char_count"],
            "max_chars": clamped_chars,
            "max_events": clamped_events,
            "hint": (
                "Pass retrieval_id (and memory_id) to cite when you rely on these source events."
            ),
        }

    def _recall(self, strategy: Strategy, asked: str | None) -> Recalled:
        """Recall in this session. An unreachable ledger gives a result with a reason
        rather than an error, so the agent can carry on without memory."""
        try:
            client = self._client_or_raise()
            if isinstance(strategy, ranking.TextMatch):
                strategy = replace(strategy, index_keeps_digits=self._index_keeps_digits(client))
            return run_recall(
                client,
                strategy,
                lambda request: self._event(client, "memory_recall", asked, request),
            )
        except (AgentMemoryError, ConfigError, duckdb.Error) as exc:
            self._reset()
            return Recalled(strategy.name, reason=f"{type(exc).__name__}: {exc}")

    def _index_keeps_digits(self, client: MemoryClient) -> bool:
        """Whether the index the server reads keeps digits. A server started before the
        migration existed goes on serving the index that drops them, and a recall is
        recorded under the name of the index that answered it."""
        if not self._keeps_digits:
            _, applied = client.query(
                f"SELECT 1 FROM schema_migrations WHERE version = {ranking.DIGITS_MIGRATION}"
            )
            self._keeps_digits = bool(applied)
        return self._keeps_digits

    def remember(
        self,
        content: str,
        memory_type: str,
        scope: str | None = None,
        key: str | None = None,
        confidence: float = 0.7,
        importance: float = 0.5,
        trust_level: str = "agent",
        supersedes: str | None = None,
        source_event_ids: Sequence[str] | None = None,
        valid_from: str | None = None,
        expires_at: str | None = None,
        valid_to: str | None = None,
    ) -> dict[str, Any]:
        content = (content or "").strip()
        if not content:
            raise ToolError("content is required")
        if trust_level not in TRUST_LEVELS:
            raise ToolError(f"trust_level must be one of {', '.join(TRUST_LEVELS)}")
        if not 0 <= confidence <= 1 or not 0 <= importance <= 1:
            raise ToolError("confidence and importance must be between 0 and 1")
        if supersedes is not None:
            supersedes = _uuid(supersedes, "supersedes")
        sources = [_uuid(e, "source_event_ids") for e in (source_event_ids or [])]
        scope = self._normalize_write_scope(scope)
        key = self.redactor().value(key)[0]
        redacted, _ = self.redactor().text(content)
        spec = {
            "content": redacted,
            "type": memory_type,
            "scope": scope,
            "key": key,
            "confidence": confidence,
            "importance": importance,
            "trust_level": trust_level,
            "supersedes": supersedes,
            "valid_from": valid_from,
            "expires_at": expires_at,
            "valid_to": valid_to,
            "metadata": None,
        }
        return self._write_memory(spec, sources)

    def _write_memory(
        self,
        spec: dict[str, Any],
        sources: Sequence[str],
    ) -> dict[str, Any]:
        """Use the same lifecycle plan as queued replay and entity merges."""
        allow_user_trust = _ALLOW_EXTRACTED_USER_TRUST.get()
        spec = {**spec, "source_event_ids": list(sources)}
        try:
            if not allow_user_trust:
                check_trust_level(self.agent_id, spec["trust_level"])
            validate_interval(spec)
        except LifecycleError as exc:
            raise ToolError(str(exc)) from None
        content = spec["content"]
        try:
            client = self._client_or_raise()
            if spec["type"] not in self._vocabulary(client, "memory_types", "type"):
                raise ToolError(
                    "type must be one of "
                    + ", ".join(sorted(self._vocabulary(client, "memory_types", "type")))
                )
            event = self._event(client, "memory_write", content, spec)
            row = {
                "memory_id": client.new_ids()[0],
                **{
                    k: spec[k]
                    for k in (
                        "scope",
                        "type",
                        "key",
                        "content",
                        "confidence",
                        "importance",
                        "trust_level",
                        "supersedes",
                        "metadata",
                    )
                },
                "content_hash": blobs.content_hash(content),
                "valid_from": _ts(spec.get("valid_from")),
                "valid_to": _ts(spec.get("valid_to")),
                "expires_at": _ts(spec.get("expires_at")),
                "created_by_session": self.session_id,
            }

            def attempt() -> tuple[LifecyclePlan, str, bool, list[str]]:
                known = self._existing_events(client, sources)
                plan = LifecyclePlan(client)
                mid, duplicate = plan.remember(
                    row,
                    event_id=event["event_id"],
                    actor=self.agent_id,
                    sources=[
                        {
                            "event_id": event["event_id"],
                            "relation": "user_stated"
                            if spec["trust_level"] == "user"
                            else "derived_from",
                        },
                        *({"event_id": eid, "relation": "derived_from"} for eid in known),
                    ],
                )
                client.insert([("events", [event]), *plan.rows])
                return plan, mid, duplicate, known

            plan, mid, duplicate, known_sources = retrying(
                attempt, conflict_retries=self._conflict_retries
            )
            correction = {}
            if spec.get("supersedes"):
                _, proposals = client.query(
                    "SELECT correction_status, pending_reason FROM memory_proposal_status "
                    f"WHERE successor_id = {sql_literal(mid)} "
                    f"AND predecessor_id = {sql_literal(plan.resolve(spec['supersedes']))}"
                )
                if proposals:
                    correction = {
                        "correction_status": proposals[0][0],
                        "correction_pending_reason": proposals[0][1],
                    }
            quarantined = plan.content_quarantined.get(mid)
            return {
                "memory_id": mid,
                "deduplicated": duplicate,
                "queued": False,
                "status": self._status_of(client, mid),
                "pending_reason": self._pending_reason(client, mid),
                "ignored_source_event_ids": sorted(set(sources) - set(known_sources)),
                **(
                    {"quarantine_reason": format_reason(quarantined)}
                    if quarantined and not duplicate
                    else {}
                ),
                **correction,
            }
        except (AgentMemoryError, ConfigError, duckdb.Error) as exc:
            if is_validation_error(exc):
                raise ToolError(f"memory write conflict or validation failure: {exc}") from None
            self._reset()
            # Replay cannot distinguish trusted local extraction from a spoofed stream
            # record, so downgrade offline extracted user-trust writes to agent trust.
            queued_spec = (
                {**spec, "trust_level": "agent"}
                if allow_user_trust
                and spec["trust_level"] == "user"
                and self.agent_id != HUMAN_AGENT
                else spec
            )
            return self._queue(
                "memory_write",
                content,
                memory=queued_spec,
                reason=f"{type(exc).__name__}: {exc}",
            )

    def cite(
        self,
        retrieval_id: str | None = None,
        memory_ids: Sequence[str] | None = None,
        context_event_ids: Sequence[str] | None = None,
        answer_event_id: str | None = None,
        *,
        answer_source_key: str | None = None,
        from_hook: bool = False,
    ) -> dict[str, Any]:
        links: list[dict[str, Any]] = []
        if retrieval_id:
            links.append(
                {"link_type": "retrieval", "retrieval_id": _uuid(retrieval_id, "retrieval_id")}
            )
        for mid in memory_ids or []:
            links.append({"link_type": "cited_memory", "memory_id": _uuid(mid, "memory_ids")})
        for eid in context_event_ids or []:
            links.append(
                {"link_type": "context_event", "context_event_id": _uuid(eid, "context_event_ids")}
            )
        if not links:
            raise ToolError("cite needs a retrieval_id, memory_ids, or context_event_ids")
        if answer_event_id and answer_source_key:
            raise ToolError("pass at most one of answer_event_id or answer_source_key")
        source_key = (answer_source_key or "").strip() or None
        try:
            client = self._client_or_raise()
            rows: dict[str, list[dict[str, Any]]] = {}
            explicit: str | None = None
            if answer_event_id:
                explicit = _uuid(answer_event_id, "answer_event_id")
            elif source_key is not None:
                explicit = ids.event_id(
                    self.agent_id, self.harness_session_id, "assistant_msg", source_key
                )
            elif from_hook:
                _, latest_rows = client.query(
                    "SELECT event_id FROM events "
                    f"WHERE session_id = {sql_literal(self.session_id)} "
                    "AND kind = 'assistant_msg' "
                    "AND NOT coalesce("
                    "try_cast(json_extract_string(payload::JSON, '$.placeholder') AS BOOLEAN), "
                    "false) "
                    "AND coalesce(json_extract_string(payload::JSON, '$.part'), '') != 'thinking' "
                    "ORDER BY ts DESC, recorded_at DESC LIMIT 1"
                )
                if latest_rows:
                    explicit = str(latest_rows[0][0])

            missing_explicit = explicit is not None and not self._existing_events(
                client, [explicit]
            )
            if missing_explicit and from_hook and source_key is not None and explicit is not None:
                # Hook cites fire at turn_end concurrently with mem records; wait briefly so
                # context_links binds directly to the real assistant_msg without a placeholder.
                deadline = time.monotonic() + 0.5
                while missing_explicit and time.monotonic() < deadline:
                    time.sleep(0.04)
                    missing_explicit = not self._existing_events(client, [explicit])
            used_placeholder = explicit is None or missing_explicit
            if used_placeholder:
                placeholder = self._event(
                    client,
                    "assistant_msg",
                    None,
                    {
                        "placeholder": True,
                        "retrieval_id": retrieval_id,
                        **({"explicit_answer_event_id": explicit} if explicit else {}),
                    },
                )
                answer_event_id = placeholder["event_id"]
                rows["events"] = [placeholder]
            else:
                answer_event_id = explicit
            rows["context_links"] = [
                {
                    "answer_event_id": answer_event_id,
                    "link_type": link["link_type"],
                    "retrieval_id": link.get("retrieval_id"),
                    "memory_id": link.get("memory_id"),
                    "context_event_id": link.get("context_event_id"),
                }
                for link in links
            ]
            client.insert(rows)
            if used_placeholder:
                retrying(
                    lambda: reconcile_answers(
                        client, [self.session_id], placeholder_event_ids=[str(answer_event_id)]
                    ),
                    conflict_retries=self._conflict_retries,
                )
        except (AgentMemoryError, ConfigError, duckdb.Error) as exc:
            self._reset()
            return {"degraded": True, "reason": f"{type(exc).__name__}: {exc}", "links": 0}
        return {
            "degraded": False,
            "answer_event_id": explicit or answer_event_id,
            "links": len(links),
            "bound_directly": not used_placeholder,
            **({"placeholder_event_id": answer_event_id} if missing_explicit else {}),
        }

    def review(
        self,
        action: str,
        memory_id: str,
        reason: str,
        related_memory_id: str | None = None,
    ) -> dict[str, Any]:
        if action not in REVIEW_ACTIONS:
            raise ToolError("action must be one of " + ", ".join(sorted(REVIEW_ACTIONS)))
        try:
            # Refused before anything is written or queued.
            check_asker(self.agent_id, action)
        except LifecycleError as exc:
            raise ToolError(str(exc)) from None
        memory_id = _uuid(memory_id, "memory_id")
        if related_memory_id is not None:
            related_memory_id = _uuid(related_memory_id, "related_memory_id")
        if not (reason or "").strip():
            raise ToolError("reason is required")
        original_reason = reason
        reason = self.redactor().text(reason)[0]
        spec = {
            "memory_id": memory_id,
            "action": action,
            "actor": self.agent_id,
            "related_memory_id": related_memory_id,
            "reason": reason,
        }
        try:
            client = self._client_or_raise()
            event = self._event(client, "memory_write", original_reason, {"review": spec})
            action_id = client.new_ids()[0]

            def attempt() -> str:
                plan = LifecyclePlan(client)
                resolved = plan.review(
                    {
                        "action_id": action_id,
                        "session_id": self.session_id,
                        "event_id": event["event_id"],
                        **spec,
                    }
                )
                client.insert([("events", [event]), *plan.rows])
                return resolved

            resolved = retrying(attempt, conflict_retries=self._conflict_retries)
            return {
                "memory_id": memory_id,
                "action": action,
                "queued": False,
                "resolved_memory_id": resolved,
                "status": self._status_of(client, resolved),
                "pending_reason": self._pending_reason(client, resolved),
            }
        except (AgentMemoryError, ConfigError, duckdb.Error) as exc:
            if is_validation_error(exc):
                raise ToolError(f"review conflict or validation failure: {exc}") from None
            self._reset()
            return self._queue(
                "memory_write", reason, action=spec, reason=f"{type(exc).__name__}: {exc}"
            )

    def status(self) -> dict[str, Any]:
        spool = Spool(self.cfg.spool_dir)
        info: dict[str, Any] = {
            "agent_id": self.agent_id,
            "session_id": self.session_id,
            "harness_session_id": self.harness_session_id,
            "project": self.project,
            "server": self.cfg.uri,
            "spool_pending_lines": sum(s.lines for s in spool.status()),
            "spool_rejected_lines": sum(s.lines for s in spool.rejected()),
        }
        try:
            client = self._client_or_raise()
            _, rows = client.query(
                "SELECT kind, count(*) FROM events "
                f"WHERE session_id = {sql_literal(self.session_id)} GROUP BY kind ORDER BY kind"
            )
            info["reachable"] = True
            info["events_this_session"] = {str(k): int(n) for k, n in rows}
        except (AgentMemoryError, ConfigError, duckdb.Error) as exc:
            self._reset()
            info["reachable"] = False
            info["reason"] = f"{type(exc).__name__}: {exc}"
        return info

    # Graph: relations stored as fact memories, traversed with a recursive CTE

    def relate(
        self,
        subject: str,
        predicate: str,
        object: str,
        subject_type: str | None = None,
        object_type: str | None = None,
        content: str | None = None,
        scope: str | None = None,
        confidence: float = 0.7,
        importance: float = 0.5,
        trust_level: str = "agent",
        source_event_ids: Sequence[str] | None = None,
        valid_from: str | None = None,
        expires_at: str | None = None,
        valid_to: str | None = None,
    ) -> dict[str, Any]:
        redact = self.redactor()
        try:
            relation = Relation(
                redact.text(subject or "")[0],
                redact.text(predicate or "")[0],
                redact.text(object or "")[0],
                redact.value(subject_type)[0],
                redact.value(object_type)[0],
            )
        except ValueError as exc:
            raise ToolError(str(exc)) from None
        if trust_level not in TRUST_LEVELS:
            raise ToolError(f"trust_level must be one of {', '.join(TRUST_LEVELS)}")
        if not 0 <= confidence <= 1 or not 0 <= importance <= 1:
            raise ToolError("confidence and importance must be between 0 and 1")
        sources = [_uuid(e, "source_event_ids") for e in (source_event_ids or [])]
        scope = self._normalize_write_scope(scope)
        redacted, _ = redact.text((content or "").strip() or relation.sentence)
        spec = {
            "content": redacted,
            "type": "fact",
            "scope": scope,
            "key": relation.key,
            "confidence": confidence,
            "importance": importance,
            "trust_level": trust_level,
            "supersedes": None,
            "valid_from": valid_from,
            "expires_at": expires_at,
            "valid_to": valid_to,
            "metadata": relation.metadata(),
        }
        result = self._write_memory(spec, sources)
        result["key"] = relation.key
        result["triple"] = relation.triple
        return result

    def graph(
        self,
        entity: str,
        hops: int = 1,
        scopes: Sequence[str] | None = None,
        limit: int = DEFAULT_GRAPH_LIMIT,
        types: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        asked = entity
        entity = self.redactor().text(entity or "")[0]
        types = self.redactor().value(list(types) if types is not None else None)[0]
        entity_norm = normalize_entity(entity or "")
        if not entity_norm:
            raise ToolError("entity is required")
        hops = max(1, min(int(hops), MAX_HOPS))
        limit = max(1, min(int(limit), MAX_GRAPH_LIMIT))
        walk = RelationWalk(entity, entity_norm, hops, self._scopes(scopes), types, limit)
        got = self._recall(walk, asked)
        if got.reason is not None:
            return {
                "degraded": True,
                "reason": got.reason,
                "retrieval_id": None,
                "items": [],
                "triples": [],
            }
        names: dict[str, str] = {}
        for item in got.items:
            names.setdefault(normalize_entity(item["subject"]), item["subject"])
            names.setdefault(normalize_entity(item["object"]), item["object"])
        return {
            "degraded": False,
            "retrieval_id": got.retrieval_id,
            "request_event_id": got.request_event_id,
            "strategy": got.strategy,
            "entity": entity,
            "entity_norm": entity_norm,
            "hops": hops,
            "candidates": got.candidates,
            "items": got.items,
            "triples": [item["triple"] for item in got.items],
            "entities": sorted(names.values(), key=str.casefold),
            "hint": "Answer from these edges and pass retrieval_id (and the memory_ids you "
            "relied on) to cite.",
        }

    def relations(self, scopes: Sequence[str] | None = None) -> dict[str, Any]:
        """Every active relation in the scopes, oldest first. Not offered to agents as a
        tool: `mem graph` reads the whole graph through it, so that read is recorded like
        any other recall."""
        got = self._recall(RelationListing(self._scopes(scopes)), None)
        if got.reason is not None:
            return {"degraded": True, "reason": got.reason, "retrieval_id": None, "items": []}
        return {
            "degraded": False,
            "retrieval_id": got.retrieval_id,
            "request_event_id": got.request_event_id,
            "strategy": got.strategy,
            "candidates": got.candidates,
            "items": got.items,
        }

    def merge_entity(
        self,
        alias: str,
        canonical: str,
        reason: str,
        scopes: Sequence[str] | None = None,
        canonical_type: str | None = None,
        actor: str | None = None,
        retrieval_id: str | None = None,
    ) -> dict[str, Any]:
        """Entity resolution as append-only history: what `graph.apply_merge` does, in this
        session. `retrieval_id` names the recall the merge was proposed from."""
        redact = self.redactor()
        try:
            merge = EntityMerge(
                alias=redact.text(alias or "")[0],
                canonical=redact.text(canonical or "")[0],
                reason=redact.text(reason or "")[0],
                actor=redact.text(actor or self.agent_id)[0],
                scopes=self._scopes(scopes),
                canonical_type=redact.value(canonical_type)[0],
            )
        except ValueError as exc:
            raise ToolError(str(exc)) from None
        if retrieval_id is not None:
            merge = replace(merge, retrieval_id=_uuid(retrieval_id, "retrieval_id"))
        try:
            client = self._client_or_raise()
            done = apply_merge(
                client,
                merge,
                lambda content, payload: self._event(client, "memory_write", content, payload),
                redact,
            )
            return {
                "degraded": False,
                "alias": merge.alias,
                "canonical": merge.canonical,
                **done,
            }
        except (AgentMemoryError, ConfigError, duckdb.Error) as exc:
            if is_validation_error(exc):
                raise ToolError(f"merge conflict or validation failure: {exc}") from None
            self._reset()
            return {
                "degraded": True,
                "reason": f"{type(exc).__name__}: {exc}",
                "alias": merge.alias,
                "canonical": merge.canonical,
                "superseded": [],
                "retired": [],
            }

    # Helpers

    def _status_of(self, client: MemoryClient, memory_id: str) -> str | None:
        _, rows = client.query(
            f"SELECT status FROM memory_status WHERE memory_id = {sql_literal(memory_id)}"
        )
        return str(rows[0][0]) if rows else None

    def _pending_reason(self, client: MemoryClient, memory_id: str) -> str | None:
        _, rows = client.query(
            f"SELECT pending_reason FROM memory_status WHERE memory_id = {sql_literal(memory_id)}"
        )
        return rows[0][0] if rows else None

    def _existing_events(self, client: MemoryClient, event_ids: Sequence[str]) -> list[str]:
        if not event_ids:
            return []
        wanted = sql_in_list(sorted(set(event_ids)))
        _, rows = client.query(f"SELECT event_id::VARCHAR FROM events WHERE event_id IN ({wanted})")
        return [str(r[0]) for r in rows]

    def _queue(
        self,
        kind: str,
        content: str | None,
        *,
        reason: str,
        memory: dict[str, Any] | None = None,
        action: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        source_key = f"mcp:{uuid.uuid4()}"
        record = self.session.record(
            kind,
            source_key,
            role="memory",
            content=content,
            payload={"queued": True, "memory": memory, "review": action},
            memory=memory,
            action=action,
        )
        delivery = deliver(self.cfg, [record], spool_only=True)
        out: dict[str, Any] = {
            "queued": True,
            "reason": reason,
            "spool": [str(p) for p in delivery.spooled],
        }
        if memory is not None:
            out["memory_id"] = ids.memory_id(self.agent_id, self.harness_session_id, source_key)
            out["deduplicated"] = False
        if action is not None:
            out["memory_id"] = action["memory_id"]
            out["action"] = action["action"]
        return out


def _uuid(value: str, name: str) -> str:
    value = value.strip().lower()
    if not _UUID.fullmatch(value):
        raise ToolError(f"{name} must be a UUID, got {value!r}")
    return value


def _ts(value: str | None) -> datetime | None:
    if value is None:
        return None
    try:
        return parse_ts(value)
    except ValueError as exc:
        raise ToolError(f"bad timestamp {value!r}") from exc


def _dir_name(path: str) -> str | None:
    return os.path.basename(path.rstrip("/\\")) or None


def _cwd() -> str | None:
    try:
        return os.getcwd()
    except OSError:
        return None


def _cwd_name() -> str | None:
    cwd = _cwd()
    return _dir_name(cwd) if cwd else None
