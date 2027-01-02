"""Synthetic citation/import order regressions through the real capture and MCP paths."""

from __future__ import annotations

import json
import re
from collections import deque

import pytest

from agent_memory.adapters.droid import DroidAdapter
from agent_memory.capture import attribution, ids
from agent_memory.capture.attribution import reconcile_answers
from agent_memory.capture.pipeline import deliver
from agent_memory.capture.record import SessionInfo, now
from agent_memory.capture.redact import Redactor
from agent_memory.capture.session import LedgerSession, Observed, event_row
from agent_memory.db import MemoryClient, MemoryServer, sql_literal
from agent_memory.mcp_server import MemoryTools
from tests.support import QueuedIdClient, RecordingClient, new_id


def entries(placeholder, *, duplicate=False, outcome=True):
    data = [
        {"type": "session_start", "id": "s", "timestamp": "2026-01-01T00:00:00Z"},
        {
            "type": "message",
            "id": "call-message",
            "timestamp": "2026-01-01T00:01:00Z",
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "cite-call",
                        "name": "agent-memory__cite",
                        "input": {},
                    }
                ],
            },
        },
        {
            "type": "message",
            "id": "result-message",
            "timestamp": "2026-01-01T00:02:00Z",
            "message": {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "cite-call",
                        "content": json.dumps({"answer_event_id": placeholder, "links": 1}),
                    }
                ],
            },
        },
        {
            "type": "message",
            "id": "reply",
            "timestamp": "2026-01-01T00:03:00Z",
            "message": {"role": "assistant", "content": "Synthetic answer."},
        },
    ]
    if duplicate:
        data.append(
            {
                "type": "message",
                "id": "other-reply",
                "timestamp": "2026-01-01T00:04:00Z",
                "message": {"role": "assistant", "content": "Another possible answer."},
            }
        )
    if outcome:
        data.append({"type": "agent_turn_outcome", "turnId": "turn-1", "resultKind": "text"})
    return data


def ingest(path, data, cfg, *, client_factory=MemoryClient.from_config, **options):
    path.write_text("\n".join(json.dumps(row) for row in data) + "\n")
    delivery = deliver(
        cfg,
        DroidAdapter().from_transcript(path, **options),
        deadline=10,
        client_factory=client_factory,
    )
    assert delivery.written, delivery.error


def binding(client, placeholder):
    return client.query(
        "SELECT answer_event_id::VARCHAR, reason_code FROM effective_answer_bindings "
        f"WHERE placeholder_event_id = {sql_literal(placeholder)}"
    )[1]


@pytest.mark.parametrize("graph", [False, True])
def test_empty_retrieval_remains_in_answer_audit(live_cfg, live_client, graph):
    tools = MemoryTools(live_cfg, "factory-droid", harness_session_id=f"miss-{graph}")
    try:
        result = tools.graph("no such synthetic entity") if graph else tools.recall("zzemptyzz")
        assert result["items"] == []
        assert not result["degraded"]
        cited = tools.cite(retrieval_id=result["retrieval_id"])
        _, rows = live_client.query(
            "SELECT returned, memory_id, rank, recall_outcome FROM why_answer "
            f"WHERE answer_event_id = {sql_literal(cited['answer_event_id'])}"
        )
        assert rows == [(0, None, None, "miss")]
        _, counts = live_client.query(
            "SELECT answers FROM session_summary "
            f"WHERE session_id = {sql_literal(tools.session_id)}"
        )
        assert counts == [(0,)]
    finally:
        tools.close()


def test_cite_before_import_incremental_and_ambiguous_reconciliation(
    live_cfg, live_client, tmp_path
):
    # Citation before import + repeated import binds idempotently.
    path = tmp_path / "cite-before.jsonl"
    tools = MemoryTools(live_cfg, "factory-droid", harness_session_id=path.stem)
    try:
        recall = tools.recall("zznonezz")
        placeholder = tools.cite(retrieval_id=recall["retrieval_id"])["answer_event_id"]
        data = entries(placeholder)
        ingest(path, data, live_cfg)
        ingest(path, data, live_cfg)
        answer = ids.event_id("factory-droid", path.stem, "assistant_msg", "reply")
        assert binding(live_client, placeholder) == [(answer, "unique_captured_turn")]
        _, rows = live_client.query(
            "SELECT placeholder_event_id::VARCHAR, original_answer_event_id::VARCHAR, returned "
            f"FROM why_answer WHERE answer_event_id = {sql_literal(answer)}"
        )
        assert rows == [(placeholder, placeholder, 0)]
        assert reconcile_answers(live_client, [tools.session_id]) == 0
    finally:
        tools.close()

    # Incomplete turn stays unresolved until incremental import delivers the outcome.
    inc_path = tmp_path / "incremental-cite.jsonl"
    inc_tools = MemoryTools(live_cfg, "factory-droid", harness_session_id=inc_path.stem)
    try:
        inc_recall = inc_tools.recall("zznonezz")
        inc_placeholder = inc_tools.cite(retrieval_id=inc_recall["retrieval_id"])["answer_event_id"]
        ingest(inc_path, entries(inc_placeholder, outcome=False), live_cfg)
        assert binding(live_client, inc_placeholder) == []
        ingest(inc_path, entries(inc_placeholder), live_cfg, since_key="reply")
        assert binding(live_client, inc_placeholder)[0][0] == ids.event_id(
            "factory-droid", inc_path.stem, "assistant_msg", "reply"
        )
    finally:
        inc_tools.close()

    # New ambiguous evidence appends a correction binding without rewriting history.
    amb_path = tmp_path / "ambiguous-cite.jsonl"
    amb_tools = MemoryTools(live_cfg, "factory-droid", harness_session_id=amb_path.stem)
    try:
        amb_recall = amb_tools.recall("zznonezz")
        amb_placeholder = amb_tools.cite(retrieval_id=amb_recall["retrieval_id"])["answer_event_id"]
        ingest(amb_path, entries(amb_placeholder), live_cfg)
        assert binding(live_client, amb_placeholder)[0][0]
        ingest(amb_path, entries(amb_placeholder, duplicate=True), live_cfg)
        assert binding(live_client, amb_placeholder) == [(None, "ambiguous_captured_turn")]
        _, amb_rows = live_client.query(
            "SELECT count(*) FROM answer_bindings "
            f"WHERE placeholder_event_id = {sql_literal(amb_placeholder)}"
        )
        assert amb_rows == [(2,)]
    finally:
        amb_tools.close()


def test_persisted_evidence_binding_and_placeholder_non_self_binding(
    live_cfg, live_client, tmp_path
):
    # Transcript imported before citation resolves from persisted evidence.
    path = tmp_path / "import-before-cite.jsonl"
    queued_ids: deque[str] = deque()
    tools = MemoryTools(
        live_cfg,
        "factory-droid",
        harness_session_id=path.stem,
        client_factory=QueuedIdClient.with_queue(queued_ids),
    )
    placeholder = new_id()
    try:
        ingest(path, entries(placeholder), live_cfg)
        assert binding(live_client, placeholder) == []
        recall = tools.recall("zznonezz")
        queued_ids.append(placeholder)
        assert tools.cite(retrieval_id=recall["retrieval_id"])["answer_event_id"] == placeholder
        assert binding(live_client, placeholder)[0][0] == ids.event_id(
            "factory-droid", path.stem, "assistant_msg", "reply"
        )
    finally:
        tools.close()

    # A placeholder cannot be bound as the reply named by another citation.
    self_queued: deque[str] = deque()
    self_tools = MemoryTools(
        live_cfg,
        "factory-droid",
        harness_session_id="names-a-placeholder",
        client_factory=QueuedIdClient.with_queue(self_queued),
    )
    named = new_id()
    try:
        self_recall = self_tools.recall("zznonezz")
        first = self_tools.cite(retrieval_id=self_recall["retrieval_id"], answer_event_id=named)
        self_queued.append(named)
        second = self_tools.cite(retrieval_id=self_recall["retrieval_id"])
        assert not second["degraded"], second
        assert second["answer_event_id"] == named
        assert binding(live_client, first["placeholder_event_id"]) == []
    finally:
        self_tools.close()


def test_explicit_answer_id_before_and_after_import(live_cfg, live_client, tmp_path):
    # Explicit answer_event_id when reply is already imported.
    after_path = tmp_path / "explicit-answer.jsonl"
    after_tools = MemoryTools(live_cfg, "factory-droid", harness_session_id=after_path.stem)
    try:
        ingest(after_path, entries(new_id(), outcome=False), live_cfg)
        actual = ids.event_id("factory-droid", after_path.stem, "assistant_msg", "reply")
        recall = after_tools.recall("zznonezz")
        assert (
            after_tools.cite(retrieval_id=recall["retrieval_id"], answer_event_id=actual)[
                "answer_event_id"
            ]
            == actual
        )
        _, rows = live_client.query(
            "SELECT original_answer_event_id::VARCHAR, placeholder_event_id FROM why_answer "
            f"WHERE answer_event_id = {sql_literal(actual)}"
        )
        assert rows == [(actual, None)]
    finally:
        after_tools.close()

    # Explicit answer_event_id provided before reply is imported binds on later import.
    before_path = tmp_path / "explicit-future.jsonl"
    before_tools = MemoryTools(live_cfg, "factory-droid", harness_session_id=before_path.stem)
    future_actual = ids.event_id("factory-droid", before_path.stem, "assistant_msg", "reply")
    try:
        before_recall = before_tools.recall("zznonezz")
        citation = before_tools.cite(
            retrieval_id=before_recall["retrieval_id"], answer_event_id=future_actual
        )
        assert not citation["degraded"]
        assert citation["answer_event_id"] == future_actual
        ingest(before_path, entries(new_id(), outcome=False), live_cfg)
        assert binding(live_client, citation["placeholder_event_id"]) == [
            (future_actual, "explicit_answer_id")
        ]
        _, future_rows = live_client.query(
            f"SELECT returned FROM why_answer WHERE answer_event_id = {sql_literal(future_actual)}"
        )
        assert future_rows == [(0,)]
    finally:
        before_tools.close()


def test_captured_recall_context_and_interrupted_turn_boundary(live_cfg, live_client, tmp_path):
    # Recall captured in the turn is distinct from merely returned.
    path = tmp_path / "captured-recall.jsonl"
    tools = MemoryTools(live_cfg, "factory-droid", harness_session_id=path.stem)
    try:
        recall = tools.recall("zznonezz")
        placeholder = tools.cite(retrieval_id=recall["retrieval_id"])["answer_event_id"]
        data = entries(placeholder)
        data[1:1] = [
            {
                "type": "message",
                "id": "recall-call-message",
                "timestamp": "2026-01-01T00:00:10Z",
                "message": {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "recall-call",
                            "name": "agent-memory__recall",
                            "input": {},
                        }
                    ],
                },
            },
            {
                "type": "message",
                "id": "recall-result-message",
                "timestamp": "2026-01-01T00:00:20Z",
                "message": {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "recall-call",
                            "content": json.dumps(
                                {"retrieval_id": recall["retrieval_id"], "items": []}
                            ),
                        }
                    ],
                },
            },
        ]
        ingest(path, data, live_cfg)
        actual = ids.event_id("factory-droid", path.stem, "assistant_msg", "reply")
        _, rows = live_client.query(
            "SELECT returned, captured_in_context, declared_used FROM why_answer "
            f"WHERE answer_event_id = {sql_literal(actual)}"
        )
        assert rows == [(0, True, False)]
    finally:
        tools.close()

    # A new user prompt cuts off an interrupted prior turn so its citation does not bind later.
    int_path = tmp_path / "interrupted-cite.jsonl"
    int_tools = MemoryTools(live_cfg, "factory-droid", harness_session_id=int_path.stem)
    try:
        int_recall = int_tools.recall("zznonezz")
        int_placeholder = int_tools.cite(retrieval_id=int_recall["retrieval_id"])["answer_event_id"]
        int_data = entries(int_placeholder)
        int_data.insert(
            3,
            {
                "type": "message",
                "id": "new-prompt",
                "timestamp": "2026-01-01T00:02:30Z",
                "message": {"role": "user", "content": "Different synthetic request."},
            },
        )
        ingest(int_path, int_data, live_cfg)
        assert binding(live_client, int_placeholder) == []
    finally:
        int_tools.close()


@pytest.mark.parametrize("name", ["cite", "other_server__cite", "other.cite"])
def test_unrelated_tool_cannot_create_or_invalidate_binding(live_cfg, live_client, tmp_path, name):
    path = tmp_path / ("unrelated-" + name.replace(".", "-") + ".jsonl")
    tools = MemoryTools(live_cfg, "factory-droid", harness_session_id=path.stem)
    try:
        recall = tools.recall("zznonezz")
        placeholder = tools.cite(retrieval_id=recall["retrieval_id"])["answer_event_id"]
        fake = entries(placeholder)
        fake[1]["message"]["content"][0]["name"] = name
        fake[1]["message"]["content"][0]["id"] = "unrelated-call"
        fake[2]["message"]["content"][0]["tool_use_id"] = "unrelated-call"
        fake[1]["id"] = "unrelated-call-message"
        fake[2]["id"] = "unrelated-result-message"
        ingest(path, fake, live_cfg)
        assert binding(live_client, placeholder) == []
        ingest(path, entries(placeholder), live_cfg)
        actual = ids.event_id("factory-droid", path.stem, "assistant_msg", "reply")
        assert binding(live_client, placeholder) == [(actual, "unique_captured_turn")]
        fake[3]["id"] = "wrong-reply"
        ingest(path, fake, live_cfg)
        assert binding(live_client, placeholder) == [(actual, "unique_captured_turn")]
    finally:
        tools.close()


@pytest.fixture
def fresh(cfg):
    """A server on a ledger nothing has cited from yet, which the module's shared one is not."""
    server = MemoryServer(cfg, export_interval_hours=0)
    server.start()
    try:
        with MemoryClient.from_config(cfg) as client:
            yield cfg, client
    finally:
        server.stop()


def uncited(name):
    """A session with a reply and no citation."""
    return [row for row in entries(new_id()) if row.get("id") in ("s", "reply")] + [
        {"type": "agent_turn_outcome", "turnId": f"turn-{name}", "resultKind": "text"}
    ]


def test_write_opens_payload_only_for_unbound_placeholders(fresh, tmp_path):
    """Binding runs after every write: it reads no payloads when no citation waits, and only
    opens the payloads of placeholders that remain unbound."""
    cfg, client = fresh
    ingest(tmp_path / "before.jsonl", uncited("before"), cfg)
    seen_empty: list[tuple[str, int]] = []
    ingest(
        tmp_path / "after.jsonl",
        uncited("after"),
        cfg,
        client_factory=RecordingClient.recording(seen_empty),
    )
    assert seen_empty
    assert [sql for sql, _ in seen_empty if "payload" in sql] == []

    path = tmp_path / "cited.jsonl"
    ingest(path, uncited("cited"), cfg)
    reply = ids.event_id("factory-droid", path.stem, "assistant_msg", "reply")
    tools = MemoryTools(cfg, "factory-droid", harness_session_id="citing")
    try:
        recall = tools.recall("zznonezz")
        named = tools.cite(retrieval_id=recall["retrieval_id"], answer_event_id=reply)
        assert named["answer_event_id"] == reply
        assert "placeholder_event_id" not in named
        placeholder = tools.cite(retrieval_id=recall["retrieval_id"])["answer_event_id"]
    finally:
        tools.close()
    seen: list[tuple[str, int]] = []
    ingest(
        tmp_path / "elsewhere.jsonl",
        uncited("elsewhere"),
        cfg,
        client_factory=RecordingClient.recording(seen),
    )
    opened = [sql for sql, _ in seen if "payload" in sql]
    assert opened
    looked_up: set[str] = set()
    for sql in opened:
        by_id = re.search(r" FROM events WHERE event_id IN \(([^)]*)\)$", sql)
        assert by_id, sql
        looked_up.update(by_id.group(1).replace("'", "").split(", "))
    assert looked_up == {placeholder}
    assert binding(client, placeholder) == []


@pytest.mark.parametrize("side", ["placeholder", "reply"])
def test_a_later_write_to_either_session_finishes_an_explicit_binding(live_cfg, live_client, side):
    reply_hsid = f"finish-{side}"
    reply = ids.event_id("factory-droid", reply_hsid, "assistant_msg", "reply")
    tools = MemoryTools(live_cfg, "factory-droid", harness_session_id=f"citing-{side}")
    try:
        recall = tools.recall("zznonezz")
        cited = tools.cite(retrieval_id=recall["retrieval_id"], answer_event_id=reply)
        placeholder = cited["placeholder_event_id"]
        # Commit the reply session and event directly so Writer's post-write reconciliation
        # has not run yet.
        reply_session = LedgerSession(
            "factory-droid",
            reply_hsid,
            SessionInfo(),
            Observed("test", "record", "test"),
        )
        reply_session.open(live_client, Redactor())
        live_client.insert(
            [
                (
                    "events",
                    [
                        event_row(
                            live_cfg.blob_dir,
                            reply_session.session_id,
                            reply,
                            "assistant_msg",
                            "answer",
                            {},
                            ts=now(),
                        )
                    ],
                )
            ]
        )
        assert binding(live_client, placeholder) == []
        elsewhere = ids.session_id("factory-droid", f"elsewhere-{side}")
        assert reconcile_answers(live_client, [elsewhere]) == 0
        assert binding(live_client, placeholder) == []
        session = tools.session_id if side == "placeholder" else reply_session.session_id
        assert reconcile_answers(live_client, [session]) == 1
        assert binding(live_client, placeholder) == [(reply, "explicit_answer_id")]
        assert reconcile_answers(live_client, [session]) == 0
    finally:
        tools.close()


def test_more_placeholders_wait_than_one_lookup_holds(live_cfg, live_client, tmp_path):
    path = tmp_path / "many-waiting.jsonl"
    replies = [
        ids.event_id("factory-droid", path.stem, "assistant_msg", key)
        for key in ("reply", "other-reply")
    ]
    tools = MemoryTools(live_cfg, "factory-droid", harness_session_id="many-citing")
    try:
        recall = tools.recall("zznonezz")
        placeholders = [
            tools.cite(retrieval_id=recall["retrieval_id"], answer_event_id=mid)[
                "placeholder_event_id"
            ]
            for mid in (*replies, new_id())
        ]
        # Bulk-insert LOOKUP_IDS (500) lexicographically earlier unbound placeholders so the
        # real cites above are forced past the first chunk boundary in both _looked_up calls.
        ts = now()
        extra_events = []
        extra_links = []
        for idx in range(attribution.LOOKUP_IDS):
            pid = f"00000000-0000-4000-8000-{idx:012x}"
            extra_events.append(
                event_row(
                    live_cfg.blob_dir,
                    tools.session_id,
                    pid,
                    "assistant_msg",
                    None,
                    {
                        "placeholder": True,
                        "explicit_answer_event_id": f"00000000-0000-4000-9000-{idx:012x}",
                    },
                    ts=ts,
                    seq=1000 + idx,
                )
            )
            extra_links.append(
                {
                    "answer_event_id": pid,
                    "link_type": "retrieval",
                    "retrieval_id": recall["retrieval_id"],
                    "memory_id": None,
                    "context_event_id": None,
                }
            )
        live_client.insert([("events", extra_events), ("context_links", extra_links)])
        ingest(path, entries(new_id(), duplicate=True, outcome=False), live_cfg)
        assert [binding(live_client, mid) for mid in placeholders] == [
            [(replies[0], "explicit_answer_id")],
            [(replies[1], "explicit_answer_id")],
            [],
        ]
    finally:
        tools.close()


def test_omp_tool_commands_recall_and_cite_bind_answer(live_cfg, live_client, tmp_path):
    from agent_memory.adapters.omp_transcript import OmpAdapter

    sid = "00000000-0000-4000-8000-000000000202"
    tools = MemoryTools(live_cfg, "oh-my-pi", harness_session_id="omp-mcp-session")
    try:
        recall = tools.recall("zzompzz")
        cited = tools.cite(retrieval_id=recall["retrieval_id"])
        placeholder = cited["answer_event_id"]

        entries_data = [
            {
                "type": "session",
                "version": 3,
                "id": sid,
                "timestamp": "2027-01-01T03:00:00Z",
                "cwd": "/tmp/omp-proj",
            },
            {
                "type": "message",
                "id": "u1",
                "timestamp": "2027-01-01T03:00:01Z",
                "message": {"role": "user", "content": [{"type": "text", "text": "Answer?"}]},
            },
            {
                "type": "message",
                "id": "a1",
                "timestamp": "2027-01-01T03:00:02Z",
                "message": {
                    "role": "assistant",
                    "provider": "llama.cpp",
                    "model": "ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M",
                    "stopReason": "toolUse",
                    "content": [
                        {
                            "type": "toolCall",
                            "id": "bash_1",
                            "name": "bash",
                            "arguments": {"command": "recall --help && recall && cite"},
                        }
                    ],
                },
            },
            {
                "type": "message",
                "id": "tr1",
                "timestamp": "2027-01-01T03:00:03Z",
                "message": {
                    "role": "toolResult",
                    "toolCallId": "bash_1",
                    "toolName": "bash",
                    "isError": False,
                    "content": [{"type": "text", "text": "ok"}],
                    "details": {
                        "toolCommands": [
                            {
                                "tool": "mcp__agent_memory_cite",
                                "mode": "help",
                                "exitCode": 0,
                                "args": {},
                                "inner": {
                                    "serverName": "agent-memory",
                                    "mcpToolName": "cite",
                                    "isError": False,
                                    "structuredContent": {"answer_event_id": new_id()},
                                },
                            },
                            {
                                "tool": "mcp__agent_memory_recall",
                                "mode": "execute",
                                "exitCode": 0,
                                "args": {"query": "zzompzz"},
                                "inner": {
                                    "serverName": "agent-memory",
                                    "mcpToolName": "recall",
                                    "isError": False,
                                    "structuredContent": {
                                        "degraded": False,
                                        "retrieval_id": recall["retrieval_id"],
                                    },
                                },
                            },
                            {
                                "tool": "mcp__agent_memory_cite",
                                "mode": "execute",
                                "exitCode": 0,
                                "args": {"retrieval_id": recall["retrieval_id"]},
                                "inner": {
                                    "serverName": "agent-memory",
                                    "mcpToolName": "cite",
                                    "isError": False,
                                    "structuredContent": {
                                        "degraded": False,
                                        "answer_event_id": placeholder,
                                        "links": 1,
                                    },
                                },
                            },
                        ]
                    },
                },
            },
            {
                "type": "message",
                "id": "reply-omp",
                "timestamp": "2027-01-01T03:00:04Z",
                "message": {
                    "role": "assistant",
                    "provider": "llama.cpp",
                    "model": "ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M",
                    "stopReason": "stop",
                    "content": [{"type": "text", "text": "OMP synthetic answer."}],
                },
            },
        ]
        path = tmp_path / f"2027-01-01T03-00-00-000Z_{sid}.jsonl"
        path.write_text("\n".join(json.dumps(row) for row in entries_data) + "\n")
        delivery = deliver(live_cfg, OmpAdapter().from_transcript(path), deadline=10)
        assert delivery.written, delivery.error

        expected_reply = ids.event_id("oh-my-pi", sid, "assistant_msg", "reply-omp")
        assert binding(live_client, placeholder) == [(expected_reply, "unique_captured_turn")]
        _, captured = live_client.query(
            "SELECT captured_retrieval_ids::VARCHAR[] FROM effective_answer_bindings "
            f"WHERE placeholder_event_id = {sql_literal(placeholder)}"
        )
        assert captured == [([recall["retrieval_id"]],)]
    finally:
        tools.close()


def test_omp_single_underscore_direct_mcp_call_binds_answer(live_cfg, live_client, tmp_path):
    from agent_memory.adapters.omp_transcript import OmpAdapter

    sid = "00000000-0000-4000-8000-000000000303"
    tools = MemoryTools(live_cfg, "oh-my-pi", harness_session_id="omp-direct-session")
    try:
        recall = tools.recall("zzdirectzz")
        cited = tools.cite(retrieval_id=recall["retrieval_id"])
        placeholder = cited["answer_event_id"]

        entries_data = [
            {
                "type": "session",
                "version": 3,
                "id": sid,
                "timestamp": "2027-01-01T04:00:00Z",
                "cwd": "/tmp/omp-proj",
            },
            {
                "type": "message",
                "id": "u1",
                "timestamp": "2027-01-01T04:00:01Z",
                "message": {"role": "user", "content": [{"type": "text", "text": "Answer?"}]},
            },
            {
                "type": "message",
                "id": "a1",
                "timestamp": "2027-01-01T04:00:02Z",
                "message": {
                    "role": "assistant",
                    "provider": "ollama",
                    "model": "gemma4:26b",
                    "stopReason": "toolUse",
                    "content": [
                        {
                            "type": "toolCall",
                            "id": "c_rec",
                            "name": "mcp__agent_memory_recall",
                            "arguments": {"query": "zzdirectzz"},
                        },
                        {
                            "type": "toolCall",
                            "id": "c_cite",
                            "name": "mcp__agent_memory_cite",
                            "arguments": {"retrieval_id": recall["retrieval_id"]},
                        },
                    ],
                },
            },
            {
                "type": "message",
                "id": "tr_rec",
                "timestamp": "2027-01-01T04:00:02.500Z",
                "message": {
                    "role": "toolResult",
                    "toolCallId": "c_rec",
                    "toolName": "mcp__agent_memory_recall",
                    "isError": False,
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps({"retrieval_id": recall["retrieval_id"]}),
                        }
                    ],
                    "details": {"serverName": "agent-memory", "mcpToolName": "recall"},
                },
            },
            {
                "type": "message",
                "id": "tr_cite",
                "timestamp": "2027-01-01T04:00:03Z",
                "message": {
                    "role": "toolResult",
                    "toolCallId": "c_cite",
                    "toolName": "mcp__agent_memory_cite",
                    "isError": False,
                    "content": [
                        {"type": "text", "text": json.dumps({"answer_event_id": placeholder})}
                    ],
                    "details": {"serverName": "agent-memory", "mcpToolName": "cite"},
                },
            },
            {
                "type": "message",
                "id": "reply-direct",
                "timestamp": "2027-01-01T04:00:04Z",
                "message": {
                    "role": "assistant",
                    "provider": "ollama",
                    "model": "gemma4:26b",
                    "stopReason": "stop",
                    "content": [{"type": "text", "text": "Direct omp answer."}],
                },
            },
        ]
        path = tmp_path / f"{sid}.jsonl"
        path.write_text("\n".join(json.dumps(row) for row in entries_data) + "\n")
        delivery = deliver(live_cfg, OmpAdapter().from_transcript(path), deadline=10)
        assert delivery.written, delivery.error

        expected_reply = ids.event_id("oh-my-pi", sid, "assistant_msg", "reply-direct")
        assert binding(live_client, placeholder) == [(expected_reply, "unique_captured_turn")]
    finally:
        tools.close()
