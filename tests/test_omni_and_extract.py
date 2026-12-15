"""Tests for migration 0012, message_fts refresh, omni_recall_v1, prompt_auto_v1,
memory_inspect, memory_write, direct cite binding, attribution, and local extraction."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from agent_memory import model_call
from agent_memory.bridge import BridgeServer
from agent_memory.capture import ids
from agent_memory.capture.attribution import evidence_from_records
from agent_memory.capture.extract import (
    ExtractionQueue,
    ExtractJob,
    classify_turn_friction,
    extract_and_store,
    resolve_local_server,
)
from agent_memory.capture.pipeline import deliver
from agent_memory.capture.record import Record, SessionInfo
from agent_memory.config import Config
from agent_memory.db import (
    MemoryClient,
    MemoryServer,
    initialize_home,
    open_direct,
)
from agent_memory.mcp_server.tools import MemoryTools, ToolError
from agent_memory.smoke import free_port


@dataclass
class _FakeLocalServer:
    responses: list[dict[str, Any]]
    seen_prompts: list[str]
    model: str = "gemma4:26b"
    kind: str = "ollama"
    local: bool = True
    url: str = "http://localhost:11434/api/chat"

    def send(self, ask: model_call.Ask) -> model_call.Reply:
        self.seen_prompts.append(ask.prompt)
        data = self.responses.pop(0) if self.responses else {"items": []}
        return model_call.Reply(
            text=json.dumps(data),
            thinking="",
            cut_off=False,
            snapshot=self.model,
            latency_ms=5.0,
        )


@dataclass
class _FakeRemoteServer:
    model: str = "openai/gpt-4o"
    kind: str = "openrouter"
    local: bool = False
    url: str = "https://openrouter.ai/api/v1/chat/completions"

    def send(self, ask: model_call.Ask) -> model_call.Reply:
        raise AssertionError("remote server must never be called by background extractor")


def _send_bridge(
    server: BridgeServer,
    req_id: str,
    op: str,
    args: dict[str, Any],
    *,
    hsid: str = "omni-s1",
    project: str = "omni-proj",
    cwd: str = "/tmp/repos/omni-proj",
) -> dict[str, Any]:
    resp = server.handle_line(
        json.dumps(
            {
                "id": req_id,
                "op": op,
                "harness_session_id": hsid,
                "project": project,
                "cwd": cwd,
                "args": args,
            }
        )
    )
    assert resp is not None
    return resp


def test_migration_0012_search_text_and_message_fts_refresh(tmp_path):
    cfg = Config(home=tmp_path / "home", port=free_port())
    initialize_home(cfg)

    with open_direct(cfg.db_path) as con:
        cols = {row[1] for row in con.execute("PRAGMA table_info('memories')").fetchall()}
        assert "search_text" in cols
        meta = con.execute(
            "SELECT doc_count, last_indexed_ts FROM message_fts_meta WHERE singleton = 1"
        ).fetchone()
        assert meta is not None
        assert meta[0] == 0

    server = MemoryServer(cfg, export_interval_hours=0)
    server.start()
    try:
        t0 = datetime(2026, 4, 1, 12, 0, tzinfo=UTC)
        deliver(
            cfg,
            [
                Record(
                    agent_id="oh-my-pi",
                    harness_session_id="fts-s1",
                    kind="user_msg",
                    role="user",
                    content="Deploy corvus telemetry to port 9494 using uv run mem serve",
                    ts=t0,
                    source_key="msg:u1",
                    session=SessionInfo(project="omni-proj", cwd="/tmp/omni-proj"),
                ),
                Record(
                    agent_id="oh-my-pi",
                    harness_session_id="fts-s1",
                    kind="assistant_msg",
                    role="assistant",
                    content="Thinking draft should be skipped",
                    payload={"part": "thinking"},
                    ts=t0 + timedelta(seconds=1),
                    source_key="msg:a_think",
                    session=SessionInfo(project="omni-proj", cwd="/tmp/omni-proj"),
                ),
                Record(
                    agent_id="oh-my-pi",
                    harness_session_id="fts-s1",
                    kind="assistant_msg",
                    role="assistant",
                    content="Confirmed port 9494 is healthy after mem serve restart.",
                    ts=t0 + timedelta(seconds=2),
                    source_key="msg:a1",
                    session=SessionInfo(project="omni-proj", cwd="/tmp/omni-proj"),
                ),
                Record(
                    agent_id="oh-my-pi",
                    harness_session_id="fts-s1",
                    kind="tool_result",
                    role="tool",
                    content="Tool output must not enter message_fts_docs",
                    ts=t0 + timedelta(seconds=3),
                    source_key="msg:t1",
                    session=SessionInfo(project="omni-proj", cwd="/tmp/omni-proj"),
                ),
            ],
        )

        # First refresh indexes only the two eligible messages (skips thinking + tool).
        res = server.refresh_message_fts(force=False, min_new_docs=10)
        assert res.rebuilt is True
        assert res.added_docs == 2
        assert res.doc_count == 2

        # Deliver a newer event AFTER last_indexed_ts (unindexed recency tail).
        deliver(
            cfg,
            [
                Record(
                    agent_id="oh-my-pi",
                    harness_session_id="fts-s1",
                    kind="user_msg",
                    role="user",
                    content="Remember to check corvus tailbeacon 7788 before shipping.",
                    ts=t0 + timedelta(seconds=60),
                    source_key="msg:u2_tail",
                    session=SessionInfo(project="omni-proj", cwd="/tmp/omni-proj"),
                ),
            ],
        )

        # Post-bootstrap refresh below min_new_docs skips rebuild, leaving u2_tail unindexed.
        skipped = server.refresh_message_fts(force=False, min_new_docs=10)
        assert skipped.rebuilt is False
        assert skipped.added_docs == 0
        assert skipped.doc_count == 2

        tools = MemoryTools(cfg, "oh-my-pi", harness_session_id="fts-search", project="omni-proj")
        try:
            mem = tools.memory_write(
                content="Always run uv run pytest before committing corvus changes.",
                memory_type="procedure",
                key="corvus|testing|pytest",
                importance=0.9,
            )
            rel = tools.memory_write(
                relation={
                    "subject": "corvus",
                    "predicate": "depends on",
                    "object": "agent-memory",
                    "subject_type": "SERVICE",
                    "object_type": "SERVICE",
                },
                importance=0.8,
            )
            assert mem["status"] == "active"
            assert rel["status"] == "active"

            # Omni-search hits memories leg, graph leg, AND indexed events leg in one retrieval.
            omni = tools.memory_search(query="corvus port 9494 pytest")
            assert omni["degraded"] is False
            assert omni["strategy"] == "omni_recall_v1"
            assert omni["retrieval_id"] is not None
            assert any(m["memory_id"] == mem["memory_id"] for m in omni["memories"])
            assert any(g["memory_id"] == rel["memory_id"] for g in omni["graph"])
            assert any("9494" in e["content"] for e in omni["events"])

            # Verify one retrieval_id logged BOTH retrieval_items and retrieval_event_items!
            with MemoryClient.from_config(cfg) as client:
                _, mem_items = client.query(
                    "SELECT count(*) FROM retrieval_items "
                    f"WHERE retrieval_id = '{omni['retrieval_id']}'"
                )
                _, ev_items = client.query(
                    "SELECT count(*) FROM retrieval_event_items "
                    f"WHERE retrieval_id = '{omni['retrieval_id']}'"
                )
                assert mem_items[0][0] >= 2
                assert ev_items[0][0] >= 1

            # Omni-search also catches unindexed recency tail events (ts >= last_indexed_ts)!
            tail_hit = tools.memory_search(query="tailbeacon 7788")
            assert tail_hit["degraded"] is False
            assert any("tailbeacon 7788" in e["content"] for e in tail_hit["events"])
            assert tail_hit["events"][0]["score_components"]["indexed"] == 0.0
        finally:
            tools.close()
    finally:
        server.stop()


def test_prompt_context_dedup_min_score_and_bounds(live_cfg, live_client):
    tools = MemoryTools(
        live_cfg, "oh-my-pi", harness_session_id="prompt-ctx-s1", project="prompt-proj"
    )
    try:
        m1 = tools.memory_write(
            content="Run bun run ci to typecheck, lint, and test corvus.",
            memory_type="procedure",
            scope="prompt-proj",
            importance=0.9,
        )
        m2 = tools.memory_write(
            relation={
                "subject": "corvus",
                "predicate": "installs into",
                "object": "omp extensions",
            },
            scope="prompt-proj",
            importance=0.8,
        )

        hit = tools.prompt_context(
            query="How do I run ci for corvus?",
            scopes=["prompt-proj"],
        )
        assert hit["degraded"] is False
        assert hit["strategy"] == "prompt_auto_v1"
        assert hit["retrieval_id"] is not None
        assert hit["shown_count"] >= 1
        assert hit["text"].startswith("# Relevant memories\n")
        assert f"[mem:{m1['memory_id'][-8:]}]" in hit["text"]
        # UUIDv7 shares a timestamp prefix on back-to-back writes; trailing 8 chars differ.
        assert m1["memory_id"][-8:] != m2["memory_id"][-8:]

        # Excluding shown IDs suppresses already-injected memories on subsequent turns.
        deduped = tools.prompt_context(
            query="How do I run ci for corvus?",
            scopes=["prompt-proj"],
            exclude_memory_ids=[m1["memory_id"], m2["memory_id"]],
        )
        assert deduped["shown_count"] == 0
        assert deduped["text"] == ""

        # High min_score suppresses weak/no matches cleanly.
        strict = tools.prompt_context(
            query="How do I run ci for corvus?",
            scopes=["prompt-proj"],
            min_score=999.0,
        )
        assert strict["shown_count"] == 0
        assert strict["text"] == ""
    finally:
        tools.close()


def test_memory_inspect_and_memory_write_batch(live_cfg):
    tools = MemoryTools(
        live_cfg, "oh-my-pi", harness_session_id="inspect-s1", project="inspect-proj"
    )
    try:
        # Single write defaults to type="fact".
        single = tools.memory_write(content="Inspect service listens on port 4141.")
        assert single["status"] == "active"

        # Batch write with both a memory and a relation.
        batch = tools.memory_write(
            items=[
                {
                    "content": "Prefer strict TypeScript without type assertions.",
                    "type": "preference",
                },
                {
                    "relation": {
                        "subject": "billing-worker",
                        "predicate": "reads",
                        "object": "ledger-db",
                    }
                },
            ]
        )
        assert batch["batch"] is True
        assert batch["written"] == 2
        assert len(batch["results"]) == 2

        # Inspect graph entity.
        g = tools.memory_inspect(entity="billing-worker")
        assert g["mode"] == "graph"
        assert g["degraded"] is False
        assert any("billing-worker" in t for t in g["triples"])

        # Inspect memory sources.
        src = tools.memory_inspect(memory_id=single["memory_id"])
        assert src["mode"] == "memory_sources"
        assert src["found"] is True

        # Inspect status when no target is supplied.
        st = tools.memory_inspect()
        assert st["mode"] == "status"
        assert st["reachable"] is True

        # More than one target raises ToolError.
        with pytest.raises(ToolError, match="at most one"):
            tools.memory_inspect(memory_id=single["memory_id"], entity="billing-worker")
    finally:
        tools.close()


def test_cite_direct_answer_source_key_and_from_hook(live_cfg, live_client):
    hsid = "cite-direct-s1"
    project = "cite-direct-proj"
    t0 = datetime(2026, 4, 2, 10, 0, tzinfo=UTC)

    # Deliver a real assistant_msg BEFORE cite.
    deliver(
        live_cfg,
        [
            Record(
                agent_id="oh-my-pi",
                harness_session_id=hsid,
                kind="assistant_msg",
                role="assistant",
                content="Use uv run pytest for tests.",
                ts=t0,
                source_key="msg:reply-1",
                session=SessionInfo(project=project, cwd="/tmp/cite-direct"),
            )
        ],
    )
    expected_eid1 = ids.event_id("oh-my-pi", hsid, "assistant_msg", "msg:reply-1")

    tools = MemoryTools(live_cfg, "oh-my-pi", harness_session_id=hsid, project=project)
    try:
        mem = tools.memory_write(content="Tests run via uv run pytest.", scope=project)
        rec = tools.memory_search(query="pytest", scopes=[project])

        # 1. answer_source_key binds directly when real event already exists (no placeholder!).
        c1 = tools.cite(
            retrieval_id=rec["retrieval_id"],
            memory_ids=[mem["memory_id"]],
            answer_source_key="msg:reply-1",
        )
        assert c1["degraded"] is False
        assert c1["bound_directly"] is True
        assert c1["answer_event_id"] == expected_eid1
        assert "placeholder_event_id" not in c1

        # 2. from_hook=True resolves newest non-placeholder assistant_msg directly.
        c2 = tools.cite(
            retrieval_id=rec["retrieval_id"],
            memory_ids=[mem["memory_id"]],
            from_hook=True,
        )
        assert c2["degraded"] is False
        assert c2["bound_directly"] is True
        assert c2["answer_event_id"] == expected_eid1

        # 3. answer_source_key arriving BEFORE real event creates placeholder and reconciles
        #    automatically when the assistant_msg lands via deliver().
        expected_eid2 = ids.event_id("oh-my-pi", hsid, "assistant_msg", "msg:reply-2")
        c3 = tools.cite(
            retrieval_id=rec["retrieval_id"],
            memory_ids=[mem["memory_id"]],
            answer_source_key="msg:reply-2",
        )
        assert c3["degraded"] is False
        assert c3["bound_directly"] is False
        assert c3["answer_event_id"] == expected_eid2
        placeholder_id = c3["placeholder_event_id"]

        deliver(
            live_cfg,
            [
                Record(
                    agent_id="oh-my-pi",
                    harness_session_id=hsid,
                    kind="assistant_msg",
                    role="assistant",
                    content="Second reply referencing pytest.",
                    ts=t0 + timedelta(seconds=10),
                    source_key="msg:reply-2",
                    session=SessionInfo(project=project, cwd="/tmp/cite-direct"),
                )
            ],
        )

        _, bound = live_client.query(
            "SELECT answer_event_id::VARCHAR, resolution_method FROM answer_bindings "
            f"WHERE placeholder_event_id = '{placeholder_id}'"
        )
        assert bound == [(expected_eid2, "explicit_answer_id_v1")]
    finally:
        tools.close()


def test_attribution_recognizes_corvus_memory_search_and_inspect():
    t0 = datetime(2026, 4, 2, 11, 0, tzinfo=UTC)
    rid_search = "11111111-1111-1111-1111-111111111111"
    rid_inspect = "22222222-2222-2222-2222-222222222222"
    placeholder_id = "33333333-3333-3333-3333-333333333333"
    turn = {"turn_id": "turn-1", "turn_complete": True}
    records = [
        Record(
            agent_id="oh-my-pi",
            harness_session_id="attr-s1",
            kind="tool_call",
            source_key="call:search",
            ts=t0,
            payload={"extension": "corvus", "memory_op": "memory_search"},
            attribution=turn,
        ),
        Record(
            agent_id="oh-my-pi",
            harness_session_id="attr-s1",
            kind="tool_result",
            source_key="res:search",
            parent_key="call:search",
            ts=t0 + timedelta(seconds=1),
            content=json.dumps({"retrieval_id": rid_search}),
            attribution=turn,
        ),
        Record(
            agent_id="oh-my-pi",
            harness_session_id="attr-s1",
            kind="tool_call",
            source_key="call:inspect",
            ts=t0 + timedelta(seconds=2),
            payload={"extension": "corvus", "memory_op": "memory_inspect"},
            attribution=turn,
        ),
        Record(
            agent_id="oh-my-pi",
            harness_session_id="attr-s1",
            kind="tool_result",
            source_key="res:inspect",
            parent_key="call:inspect",
            ts=t0 + timedelta(seconds=3),
            content=json.dumps({"retrieval_id": rid_inspect}),
            attribution=turn,
        ),
        Record(
            agent_id="oh-my-pi",
            harness_session_id="attr-s1",
            kind="tool_call",
            source_key="call:cite",
            ts=t0 + timedelta(seconds=4),
            payload={"extension": "corvus", "memory_op": "cite"},
            attribution=turn,
        ),
        Record(
            agent_id="oh-my-pi",
            harness_session_id="attr-s1",
            kind="tool_result",
            source_key="res:cite",
            parent_key="call:cite",
            ts=t0 + timedelta(seconds=5),
            content=json.dumps({"answer_event_id": placeholder_id}),
            attribution=turn,
        ),
        Record(
            agent_id="oh-my-pi",
            harness_session_id="attr-s1",
            kind="assistant_msg",
            role="assistant",
            source_key="msg:final",
            ts=t0 + timedelta(seconds=6),
            content="Done.",
            attribution=turn,
        ),
    ]
    ev = evidence_from_records(records)
    assert len(ev) == 1
    captured_rids = {entry["retrieval_id"] for entry in ev[0]["captured_retrievals"]}
    assert captured_rids == {rid_search, rid_inspect}


def test_extract_friction_loopback_exact_values_and_standing(live_cfg, live_client, monkeypatch):
    # 1. Friction gate skips short/casual messages without waking up the model.
    assert classify_turn_friction("ok thanks").should_extract is False
    assert classify_turn_friction("fix the typo in line 4").should_extract is False
    explicit_dec = classify_turn_friction("Remember to always use uv run pytest here")
    assert explicit_dec.should_extract is True
    assert explicit_dec.has_explicit_cue is True
    inferred_dec = classify_turn_friction("The billing service runs on port 8181 instead of 8080")
    assert inferred_dec.should_extract is True
    assert inferred_dec.has_explicit_cue is False

    # 2. Strict loopback-only enforcement even when AGENT_MEMORY_JUDGE_ALLOW_REMOTE=1.
    monkeypatch.setenv("AGENT_MEMORY_JUDGE_ALLOW_REMOTE", "1")
    srv, status = resolve_local_server("openrouter:openai/gpt-4o")
    assert srv is None
    assert status == "forbidden_remote"
    monkeypatch.setenv("OLLAMA_HOST", "https://remote.example.com:11434")
    srv2, status2 = resolve_local_server("ollama:gemma4:26b")
    assert srv2 is None
    assert status2 == "forbidden_remote"
    monkeypatch.delenv("OLLAMA_HOST", raising=False)

    tools = MemoryTools(
        live_cfg, "oh-my-pi", harness_session_id="extract-s1", project="extract-proj"
    )
    try:
        # Refuses non-local server directly too.
        rem_out = extract_and_store(
            tools,
            ExtractJob(
                kind="extract_turn",
                harness_session_id="extract-s1",
                project="extract-proj",
                cwd=None,
                text="Remember to always run bun run ci before pushing.",
            ),
            server=_FakeRemoteServer(),
        )
        assert rem_out.status == "forbidden_remote"

        # 3. Redacts secrets BEFORE model call, checks exact values, and enforces split standing.
        fake = _FakeLocalServer(
            responses=[
                {
                    "items": [
                        {
                            "standing": "explicit_user",
                            "type": "procedure",
                            "content": "Always run `bun run ci` before pushing.",
                            "importance": 0.9,
                        },
                        {
                            "standing": "explicit_user",
                            "type": "fact",
                            # Hallucinated port 9999 not in source text -> must be dropped!
                            "content": "Server listens on port 9999.",
                        },
                        {
                            "standing": "inferred",
                            "type": "fact",
                            "content": "Local API uses port 4321.",
                        },
                    ]
                }
            ],
            seen_prompts=[],
        )
        secret_token = "sk-" + "a" * 41
        outcome = extract_and_store(
            tools,
            ExtractJob(
                kind="extract_turn",
                harness_session_id="extract-s1",
                project="extract-proj",
                cwd=None,
                text=(
                    f"Remember to always run `bun run ci` before pushing. "
                    f"Local API uses port 4321 (token {secret_token})."
                ),
            ),
            server=fake,
        )
        assert outcome.status == "extracted"
        assert outcome.written == 2
        assert outcome.dropped_exact_values == 1
        # Secret was redacted BEFORE the prompt ever reached the model!
        assert len(fake.seen_prompts) == 1
        assert secret_token not in fake.seen_prompts[0]
        assert "[REDACTED:" in fake.seen_prompts[0]

        # Explicit user item -> trust_level="user" (active).
        # Inferred item -> trust_level="tool" (quarantined!).
        _, rows = live_client.query(
            "SELECT m.memory_id::VARCHAR, m.trust_level, ms.status "
            "FROM memories m JOIN memory_status ms USING (memory_id) "
            f"WHERE m.memory_id IN ({', '.join(repr(mid) for mid in outcome.memory_ids)})"
        )
        by_id = {mid: (trust, st) for mid, trust, st in rows}
        assert by_id[outcome.memory_ids[0]] == ("user", "active")
        assert by_id[outcome.memory_ids[1]] == ("tool", "quarantined")

        # 4. Compaction checkpoint ALWAYS forces trust_level="tool" (quarantined),
        #    even if the model claims standing="explicit_user".
        fake_compact = _FakeLocalServer(
            responses=[
                {
                    "items": [
                        {
                            "standing": "explicit_user",
                            "type": "decision",
                            "content": "Switched storage engine to DuckDB 2.0 on port 9494.",
                        }
                    ]
                }
            ],
            seen_prompts=[],
        )
        compact_out = extract_and_store(
            tools,
            ExtractJob(
                kind="checkpoint_compact",
                harness_session_id="extract-s1",
                project="extract-proj",
                cwd=None,
                text="Session summary: we switched the storage engine to DuckDB 2.0 on port 9494.",
            ),
            server=fake_compact,
        )
        assert compact_out.status == "extracted"
        assert compact_out.written == 1
        _, c_rows = live_client.query(
            "SELECT m.trust_level, ms.status FROM memories m "
            "JOIN memory_status ms USING (memory_id) "
            f"WHERE m.memory_id = '{compact_out.memory_ids[0]}'"
        )
        assert c_rows == [("tool", "quarantined")]
    finally:
        tools.close()


def test_bridge_new_ops_and_async_extract_queue(live_cfg):
    fake = _FakeLocalServer(
        responses=[
            {
                "items": [
                    {
                        "standing": "explicit_user",
                        "type": "preference",
                        "content": "Always format Python files with `uv run ruff format`.",
                    }
                ]
            }
        ],
        seen_prompts=[],
    )
    extractor = ExtractionQueue(
        live_cfg,
        "oh-my-pi",
        runner=lambda t, j: extract_and_store(t, j, server=fake),
    )
    server = BridgeServer(live_cfg, "oh-my-pi", extractor=extractor)
    try:
        # memory_write via bridge
        w = _send_bridge(
            server,
            "mw-1",
            "memory_write",
            {"content": "Bridge omni test runs on port 5151.", "scope": "bridge-omni"},
        )
        assert w["ok"] is True
        assert w["result"]["status"] == "active"

        # memory_search via bridge
        s = _send_bridge(
            server,
            "ms-1",
            "memory_search",
            {"query": "port 5151", "scopes": ["bridge-omni"]},
        )
        assert s["ok"] is True
        assert s["result"]["strategy"] == "omni_recall_v1"
        assert len(s["result"]["memories"]) >= 1

        # prompt_context via bridge
        pc = _send_bridge(
            server,
            "pc-1",
            "prompt_context",
            {"query": "Where does bridge omni test run on port 5151?", "scopes": ["bridge-omni"]},
        )
        assert pc["ok"] is True
        assert pc["result"]["strategy"] == "prompt_auto_v1"
        assert pc["result"]["shown_count"] >= 1

        # memory_inspect via bridge
        mi = _send_bridge(
            server,
            "mi-1",
            "memory_inspect",
            {"memory_id": w["result"]["memory_id"], "scopes": ["bridge-omni"]},
        )
        assert mi["ok"] is True
        assert mi["result"]["mode"] == "memory_sources"
        assert mi["result"]["found"] is True

        # extract_turn returns immediately with accepted=True and runs asynchronously.
        ex = _send_bridge(
            server,
            "ex-1",
            "extract_turn",
            {
                "user_text": "Remember to always format Python files with `uv run ruff format`.",
                "scope": "bridge-omni",
            },
        )
        assert ex["ok"] is True
        assert ex["result"]["accepted"] is True
        assert ex["result"]["queued"] is True

        # checkpoint_compact returns immediately with accepted=True.
        cc = _send_bridge(
            server,
            "cc-1",
            "checkpoint_compact",
            {"summary": "Short"},
        )
        assert cc["ok"] is True
        assert cc["result"]["accepted"] is True

        assert extractor.drain(timeout=5.0) is True
        assert any(o.status == "extracted" and o.written == 1 for o in extractor.outcomes)
    finally:
        server.close()
