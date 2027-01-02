"""omp (oh-my-pi) historical transcript importer (`OmpAdapter`)."""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from agent_memory.adapters import HARNESS_NAMES, UnsupportedTranscript, get_adapter
from agent_memory.adapters.omp_transcript import ADAPTER_VERSION, AGENT_ID, OmpAdapter
from agent_memory.capture.pipeline import deliver
from agent_memory.capture.record import Record
from agent_memory.cli import app
from agent_memory.db import MemoryClient
from tests.support import by_key, keys_of, write_jsonl

runner = CliRunner()


def row_count(client: MemoryClient, table: str) -> int:
    _, rows = client.query(f"SELECT count(*) FROM {table}")
    return int(rows[0][0])


def realistic_omp_entries(sid: str = "14a097e5-1111-2222-3333-444455556666") -> list[dict]:
    """Synthetic omp v3 session transcript mirroring real ~/.omp/agent/sessions/**/*.jsonl."""
    return [
        {"type": "title", "title": "Fix ledger auth"},
        {
            "type": "session",
            "version": 3,
            "id": sid,
            "timestamp": "2026-11-25T03:00:00.000Z",
            "cwd": "/Users/tester/code/demo-project",
        },
        {
            "type": "model_change",
            "id": "m001",
            "parentId": None,
            "timestamp": "2026-11-25T03:00:00.100Z",
            "provider": "ollama",
            "modelId": "gemma4:26b",
        },
        {
            "type": "thinking_level_change",
            "id": "t001",
            "parentId": "m001",
            "timestamp": "2026-11-25T03:00:00.200Z",
            "thinkingLevel": "medium",
        },
        {
            "type": "session_init",
            "id": "init1",
            "parentId": "t001",
            "timestamp": "2026-11-25T03:00:00.300Z",
            "agent": "omp",
        },
        {
            "type": "message",
            "id": "5f67c9db",
            "parentId": "init1",
            "timestamp": "2026-11-25T03:00:01.000Z",
            "message": {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "Inspect README.md with token "
                            + "ghp_"
                            + "0123456789abcdef0123456789abcdef0123"
                        ),
                    }
                ],
                "attribution": "user",
                "timestamp": 1795575601000,
            },
        },
        # Non-conversation role entries observed in real omp transcripts must be ignored cleanly.
        {
            "type": "message",
            "id": "fm01",
            "parentId": "5f67c9db",
            "timestamp": "2026-11-25T03:00:01.100Z",
            "message": {
                "role": "fileMention",
                "content": [{"type": "text", "text": "README.md contents"}],
                "timestamp": 1795575601100,
            },
        },
        {
            "type": "message",
            "id": "a_tool_1",
            "parentId": "fm01",
            "timestamp": "2026-11-25T03:00:02.000Z",
            "message": {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "Let me read README.md first."},
                    {
                        "type": "toolCall",
                        "id": "call_read_1",
                        "name": "read",
                        "arguments": {"path": "README.md"},
                    },
                    {
                        "type": "toolCall",
                        "id": "call_mcp_3",
                        "name": "mcp__rec_echo_back",
                        "arguments": {"text": "hello"},
                    },
                ],
                "provider": "ollama",
                "model": "gemma4:26b",
                "stopReason": "toolUse",
                "timestamp": 1795575602000,
            },
        },
        {
            "type": "message",
            "id": "tr_1",
            "parentId": "a_tool_1",
            "timestamp": "2026-11-25T03:00:03.000Z",
            "message": {
                "role": "toolResult",
                "toolCallId": "call_read_1",
                "toolName": "read",
                "content": [{"type": "text", "text": "# Demo Project"}],
                "isError": False,
                "timestamp": 1795575603000,
            },
        },
        {
            "type": "message",
            "id": "bd326b50",
            "parentId": "tr_1",
            "timestamp": "2026-11-25T03:00:03.500Z",
            "message": {
                "role": "toolResult",
                "toolCallId": "call_mcp_3",
                "toolName": "mcp__rec_echo_back",
                "content": [{"type": "text", "text": "echo: hello"}],
                "details": {"serverName": "rec", "mcpToolName": "echo_back"},
                "isError": False,
                "timestamp": 1795575603500,
            },
        },
        {
            "type": "message",
            "id": "21a15f54",
            "parentId": "bd326b50",
            "timestamp": "2026-11-25T03:00:04.000Z",
            "message": {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "private chain of thought"},
                    {"type": "text", "text": "done"},
                ],
                "provider": "ollama",
                "model": "gemma4:26b",
                "responseId": "resp_2",
                "stopReason": "stop",
                "usage": {"input": 29, "output": 3, "totalTokens": 32},
                "timestamp": 1795575604000,
                "completedAt": 1795575604250,
            },
        },
        {
            "type": "compaction",
            "id": "7512dd62",
            "parentId": "21a15f54",
            "timestamp": "2026-11-25T03:03:10.654Z",
            "summary": "Earlier conversation summarized.",
            "shortSummary": "Summary",
            "firstKeptEntryId": "21a15f54",
            "tokensBefore": 2289,
            "tokensAfter": 2121,
            "method": "soft",
            "fromExtension": False,
        },
        {
            "type": "custom",
            "id": "4a40a89a",
            "parentId": "7512dd62",
            "timestamp": "2026-11-25T03:05:00.000Z",
            "customType": "session_exit",
            "data": {"kind": "exit", "reason": "user_quit"},
        },
    ]


def test_omp_adapter_registry_hook_refusal_and_non_session_rejection(tmp_path):
    assert "omp" in HARNESS_NAMES
    assert isinstance(get_adapter("omp"), OmpAdapter)
    assert isinstance(get_adapter("oh-my-pi"), OmpAdapter)
    assert OmpAdapter().transcript_due({"type": "session_stop"}) is None
    with pytest.raises(ValueError, match="mem records"):
        OmpAdapter().from_hook({"type": "session_start"})

    # Non-.jsonl file
    other = tmp_path / "notes.json"
    other.write_text("{}")
    with pytest.raises(UnsupportedTranscript):
        OmpAdapter().from_transcript(other)

    # omp's sidecar changes.jsonl (has type="change"/"call", no type="session")
    changes = write_jsonl(
        tmp_path / "changes.jsonl",
        [
            {"type": "call", "id": "c1", "tool": "edit"},
            {"type": "change", "id": "ch1", "path": "a.py"},
        ],
    )
    with pytest.raises(UnsupportedTranscript):
        OmpAdapter().from_transcript(changes)

    # Droid transcript uses type="session_start", not type="session"
    droid = write_jsonl(
        tmp_path / "droid.jsonl",
        [{"type": "session_start", "id": "s1", "timestamp": "2026-11-25T00:00:00Z"}],
    )
    with pytest.raises(UnsupportedTranscript):
        OmpAdapter().from_transcript(droid)


def test_omp_transcript_maps_every_entry_and_opt_in_thinking(tmp_path):
    sid = "14a097e5-1111-2222-3333-444455556666"
    path = write_jsonl(tmp_path / f"2026-11-25_{sid}.jsonl", realistic_omp_entries(sid))
    records = OmpAdapter().from_transcript(path)

    assert keys_of(records) == [
        ("session_start", sid),
        ("user_msg", "5f67c9db"),
        ("tool_call", "call_read_1"),
        ("tool_call", "call_mcp_3"),
        ("tool_result", "call_read_1"),
        ("tool_result", "call_mcp_3"),
        ("assistant_msg", "21a15f54"),
        ("outcome", "turn:5f67c9db"),
        ("compaction", "7512dd62"),
        ("session_end", "session_end:4a40a89a"),
    ]
    assert all(r.agent_id == AGENT_ID for r in records)
    assert all(r.harness_session_id == sid for r in records)
    assert not any(r.source_key.endswith("#thinking") for r in records)

    r = by_key(records)
    start = r[("session_start", sid)]
    assert start.session is not None
    assert start.session.cwd == "/Users/tester/code/demo-project"
    assert start.session.project == "demo-project"
    assert start.session.model == "ollama/gemma4:26b"
    assert start.session.metadata is not None
    assert start.session.metadata["title"] == "Fix ledger auth"
    assert start.session.metadata["agent_name"] == "omp"
    assert start.content == "Fix ledger auth"

    # Pure toolCall assistant message emits no assistant_msg (matching mapper.ts).
    assert ("assistant_msg", "a_tool_1") not in r
    # Non-conversation fileMention role is ignored.
    assert ("user_msg", "fm01") not in r

    # Tool result captures parent linkage and MCP metadata.
    mcp_res = r[("tool_result", "call_mcp_3")]
    assert mcp_res.parent_key == "call_mcp_3"
    assert mcp_res.effective_parent_kind == "tool_call"
    assert mcp_res.content == "echo: hello"
    assert mcp_res.payload is not None
    assert mcp_res.payload["mcp_server"] == "rec"
    assert mcp_res.payload["mcp_tool_name"] == "echo_back"

    # Outcome carries canonical outcome_status and turn attribution.
    outcome = r[("outcome", "turn:5f67c9db")]
    assert outcome.payload == {
        "closed_by": "session_stop",
        "outcome_status": "completed",
        "result_kind": "text",
        "stop_reason": "stop",
        "turn_id": 1,
        "prompt_entry_id": "5f67c9db",
        "last_reply_entry_id": "21a15f54",
    }
    reply = r[("assistant_msg", "21a15f54")]
    assert reply.attribution is not None
    assert (reply.attribution["turn_id"], reply.attribution["turn_complete"]) == ("5f67c9db", True)

    # Observation metadata matches transcript_import contract.
    obs = records[0].observation
    assert obs is not None
    assert obs["source_mode"] == "transcript_import"
    assert obs["adapter_version"] == ADAPTER_VERSION
    assert obs["parse_errors"] == []
    assert "thinking_omitted" in obs["exclusions"]
    assert not any(e.startswith("unsupported_entry_type:") for e in obs["exclusions"])

    with_thinking = OmpAdapter().from_transcript(path, include_thinking=True)
    rt = by_key(with_thinking)
    assert rt[("assistant_msg", "a_tool_1#thinking")].content == "Let me read README.md first."
    assert rt[("assistant_msg", "21a15f54#thinking")].content == "private chain of thought"
    assert with_thinking[0].observation is not None
    assert "thinking_omitted" not in with_thinking[0].observation["exclusions"]


def test_omp_transcript_incremental_since_key_and_since_line(tmp_path):
    entries = realistic_omp_entries()
    path = write_jsonl(tmp_path / "inc.jsonl", entries[:11])
    first = OmpAdapter().from_transcript(path)
    obs = first[0].observation
    assert obs is not None
    assert (obs["cursor_end"], obs["range_end"]) == ("21a15f54", 11)

    # Nothing new appended -> empty list.
    assert OmpAdapter().from_transcript(path, since_key="21a15f54", since_line=11) == []

    # Append compaction + session_exit -> only new entries emitted.
    write_jsonl(path, entries)
    tail = OmpAdapter().from_transcript(path, since_key="21a15f54", since_line=11)
    assert keys_of(tail) == [
        ("compaction", "7512dd62"),
        ("session_end", "session_end:4a40a89a"),
    ]
    assert tail[0].session is None

    # Mismatched since_line falls back to reading whole file; missing since_key alone raises.
    fallback = OmpAdapter().from_transcript(path, since_key="21a15f54", since_line=2)
    assert len(fallback) == len(OmpAdapter().from_transcript(path))
    with pytest.raises(ValueError, match="since_key"):
        OmpAdapter().from_transcript(path, since_key="does-not-exist")


def test_omp_transcript_malformed_interrupted_and_back_to_back_turns(tmp_path):
    entries: list[dict | str] = [
        {"type": "session", "version": 3, "id": "s-err", "timestamp": "2026-11-25T03:00:00Z"},
        {
            "type": "message",
            "id": "u1",
            "timestamp": "2026-11-25T03:00:01Z",
            "message": {
                "role": "user",
                "content": [{"type": "image", "mimeType": "image/png"}],
                "timestamp": 1795575601000,
            },
        },
        "not valid json at all",
        {
            "type": "message",
            "id": "a1",
            "timestamp": "2026-11-25T03:00:02Z",
            "message": {
                "role": "assistant",
                "content": [
                    {"type": "toolCall", "id": "tc1", "name": "bash", "arguments": {"cmd": "ls"}}
                ],
                "stopReason": "toolUse",
                "timestamp": 1795575602000,
            },
        },
    ]
    path = write_jsonl(tmp_path / "interrupted.jsonl", entries)
    records = OmpAdapter().from_transcript(path)
    r = by_key(records)

    assert r[("user_msg", "u1")].content == "[image]"
    assert ("capture_error", "transcript:interrupted.jsonl:3") in r
    outcome = r[("outcome", "turn:u1")]
    assert outcome.payload is not None
    assert outcome.payload["closed_by"] == "agent_end"
    assert outcome.payload["result_kind"] == "interrupted"
    assert outcome.payload["outcome_status"] == "interrupted"

    b2b_entries = [
        {"type": "session", "version": 3, "id": "s-b2b", "timestamp": "2026-11-25T03:00:00Z"},
        {
            "type": "message",
            "id": "u1",
            "timestamp": "2026-11-25T03:00:01Z",
            "message": {"role": "user", "content": "first prompt"},
        },
        {
            "type": "message",
            "id": "u2",
            "timestamp": "2026-11-25T03:00:02Z",
            "message": {"role": "user", "content": "second prompt"},
        },
        {
            "type": "message",
            "id": "a2",
            "timestamp": "2026-11-25T03:00:03Z",
            "message": {
                "role": "assistant",
                "content": [{"type": "text", "text": "reply to second"}],
                "stopReason": "stop",
            },
        },
    ]
    b2b_path = write_jsonl(tmp_path / "b2b.jsonl", b2b_entries)
    b2b_records = OmpAdapter().from_transcript(b2b_path)
    assert keys_of(b2b_records) == [
        ("session_start", "s-b2b"),
        ("user_msg", "u1"),
        ("user_msg", "u2"),
        ("assistant_msg", "a2"),
        ("outcome", "turn:u2"),
    ]


def test_omp_transcript_ingest_cli_is_idempotent_with_live_omp_capture(live_cfg, live_client):
    """Importing a transcript over a live-captured omp session creates zero duplicate events."""
    sid = "14a097e5-1111-2222-3333-444455556666"
    transcript = write_jsonl(
        live_cfg.home / f"2026-11-25_{sid}.jsonl",
        realistic_omp_entries(sid),
    )
    parsed = OmpAdapter().from_transcript(transcript)

    # 1. Simulate live omp extension capture via `mem records` / CaptureWriter using
    # the exact (kind, source_key) pairs emitted by adapters/omp/mapper.ts.
    live_records = [
        Record(
            agent_id=AGENT_ID,
            harness_session_id=sid,
            kind="session_start",
            source_key=sid,
            role="harness",
            ts=parsed[0].ts,
            payload={"hook": "session_start", "source": "startup"},
        ),
        Record(
            agent_id=AGENT_ID,
            harness_session_id=sid,
            kind="user_msg",
            source_key="5f67c9db",
            role="user",
            ts=parsed[1].ts,
            content="Inspect README.md",
        ),
        Record(
            agent_id=AGENT_ID,
            harness_session_id=sid,
            kind="tool_call",
            source_key="call_read_1",
            role="assistant",
            ts=parsed[2].ts,
            content='read {"path":"README.md"}',
        ),
        Record(
            agent_id=AGENT_ID,
            harness_session_id=sid,
            kind="tool_result",
            source_key="call_read_1",
            role="tool",
            parent_key="call_read_1",
            parent_kind="tool_call",
            ts=parsed[4].ts,
            content="# Demo Project",
        ),
        Record(
            agent_id=AGENT_ID,
            harness_session_id=sid,
            kind="assistant_msg",
            source_key="21a15f54",
            role="assistant",
            ts=parsed[6].ts,
            content="done",
        ),
        Record(
            agent_id=AGENT_ID,
            harness_session_id=sid,
            kind="outcome",
            source_key="turn:5f67c9db",
            role="harness",
            ts=parsed[7].ts,
            content="stop",
            payload={"closed_by": "session_stop", "outcome_status": "completed"},
        ),
    ]
    live_res = deliver(live_cfg, live_records)
    assert live_res.written is not None
    assert live_res.written.events == len(live_records)
    assert row_count(live_client, "events") == len(live_records)

    # 2. Import the full historical transcript via `mem ingest --harness omp --transcript ...`.
    res = runner.invoke(
        app,
        [
            "--home",
            str(live_cfg.home),
            "--port",
            str(live_cfg.port),
            "ingest",
            "--harness",
            "omp",
            "--transcript",
            str(transcript),
        ],
    )
    assert res.exit_code == 0, res.output
    # Only the 4 events missing from live capture (call_mcp_3 call+result, compaction, session_end)
    # are newly inserted; the 6 live-captured events are skipped without duplicating.
    assert "0 session(s), 4 event(s)" in res.output
    assert "6 already present" in res.output

    assert row_count(live_client, "sessions") == 1
    assert row_count(live_client, "events") == 10
    # Secret from the transcript was redacted by the capture writer before persisting.
    _, secret_rows = live_client.query("SELECT count(*) FROM events WHERE content LIKE '%ghp_%'")
    assert secret_rows[0][0] == 0

    # 3. Importing a second time is completely idempotent (0 inserted, 10 already present).
    res2 = runner.invoke(
        app,
        [
            "--home",
            str(live_cfg.home),
            "--port",
            str(live_cfg.port),
            "ingest",
            "--harness",
            "omp",
            "--transcript",
            str(transcript),
        ],
    )
    assert res2.exit_code == 0, res2.output
    assert "0 session(s), 0 event(s)" in res2.output
    assert "10 already present" in res2.output


def test_omp_transcript_extracts_tool_commands_and_preserves_provider_model(
    live_cfg, live_client, tmp_path
):
    """Matches observed omp 19.9.1 bash details.toolCommands and llama.cpp model IDs."""
    sid = "00000000-0000-4000-8000-000000000101"
    retrieval_id = "01a2cf32-8633-7307-b188-680014835ae0"
    placeholder_id = "01a2cf32-9999-7307-b188-680014835ae0"
    entries = [
        {
            "type": "session",
            "version": 3,
            "id": sid,
            "timestamp": "2027-01-01T03:01:31.047Z",
            "cwd": "/tmp/probe-repo",
        },
        {
            "type": "message",
            "id": "u1",
            "timestamp": "2027-01-01T03:01:31.100Z",
            "message": {"role": "user", "content": [{"type": "text", "text": "Check port."}]},
        },
        {
            "type": "message",
            "id": "a1",
            "timestamp": "2027-01-01T03:01:32.000Z",
            "message": {
                "role": "assistant",
                "provider": "llama.cpp",
                "model": "ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M",
                "stopReason": "toolUse",
                "content": [
                    {
                        "type": "toolCall",
                        "id": "call_bash_1",
                        "name": "bash",
                        "arguments": {"command": "mcp__agent_memory_recall --help && ..."},
                    }
                ],
            },
        },
        {
            "type": "message",
            "id": "tr1",
            "timestamp": "2027-01-01T03:01:32.300Z",
            "message": {
                "role": "toolResult",
                "toolCallId": "call_bash_1",
                "toolName": "bash",
                "isError": False,
                "content": [{"type": "text", "text": "ok"}],
                "details": {
                    "wallTimeMs": 295.75,
                    "toolCommands": [
                        {
                            "tool": "mcp__agent_memory_recall",
                            "mode": "help",
                            "exitCode": 0,
                            "args": {},
                            "inner": {
                                "serverName": "agent-memory",
                                "mcpToolName": "recall",
                                "isError": False,
                                "rawContent": [
                                    {"type": "text", "text": "usage: mcp__agent_memory_recall"}
                                ],
                            },
                        },
                        {
                            "tool": "mcp__agent_memory_recall",
                            "mode": "execute",
                            "exitCode": 0,
                            "args": {
                                "query": "canary port ghp_123456789012345678901234567890123456"
                            },
                            "inner": {
                                "serverName": "agent-memory",
                                "mcpToolName": "recall",
                                "isError": False,
                                "rawContent": [
                                    {
                                        "type": "text",
                                        "text": json.dumps(
                                            {"degraded": False, "retrieval_id": retrieval_id}
                                        ),
                                    }
                                ],
                                "structuredContent": {
                                    "degraded": False,
                                    "retrieval_id": retrieval_id,
                                    "candidates": 1,
                                    "items": [{"memory_id": placeholder_id}],
                                },
                            },
                        },
                    ],
                },
            },
        },
        {
            "type": "message",
            "id": "a2",
            "timestamp": "2027-01-01T03:01:33.000Z",
            "message": {
                "role": "assistant",
                "provider": "llama.cpp",
                "model": "ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M",
                "stopReason": "stop",
                "content": [{"type": "text", "text": "Port is 9931."}],
            },
        },
    ]
    transcript = write_jsonl(tmp_path / f"2027-01-01T03-01-31-047Z_{sid}.jsonl", entries)
    records = OmpAdapter().from_transcript(transcript)
    start = next(r for r in records if r.kind == "session_start")
    assert start.session is not None
    assert start.session.model == "llama.cpp/ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M"

    tr = next(r for r in records if r.kind == "tool_result")
    assert tr.payload is not None
    cmds = tr.payload["tool_commands"]
    assert len(cmds) == 2
    assert cmds[0]["mode"] == "help"
    assert cmds[0]["has_inner"] is True
    assert cmds[1]["mode"] == "execute"
    assert cmds[1]["exit_code"] == 0
    assert cmds[1]["has_inner"] is True
    assert cmds[1]["mcp_server"] == "agent-memory"
    assert cmds[1]["mcp_tool_name"] == "recall"
    assert cmds[1]["is_error"] is False
    assert cmds[1]["structured_content"]["retrieval_id"] == retrieval_id

    # Redactor must scrub secrets inside tool_commands before persisting.
    delivered = deliver(live_cfg, records)
    assert delivered.written is not None
    _, rows = live_client.query(
        "SELECT e.payload::JSON::VARCHAR FROM events e "
        "JOIN sessions s ON s.session_id = e.session_id "
        f"WHERE e.kind = 'tool_result' AND s.harness_session_id = '{sid}'"
    )
    assert len(rows) == 1
    assert "ghp_" not in rows[0][0]
    assert "[REDACTED:github_token]" in rows[0][0]


def test_omp_transcript_records_has_inner_for_pre_dispatch_errors(tmp_path):
    """Preserve has_inner=False when omp rejects CLI args before contacting mem-mcp."""
    sid = "00000000-0000-4000-8000-000000000102"
    entries = [
        {
            "type": "session",
            "version": 3,
            "id": sid,
            "timestamp": "2027-01-01T04:00:00Z",
            "cwd": "/tmp/probe-repo",
        },
        {
            "type": "message",
            "id": "u1",
            "timestamp": "2027-01-01T04:00:01Z",
            "message": {"role": "user", "content": [{"type": "text", "text": "check"}]},
        },
        {
            "type": "message",
            "id": "a1",
            "timestamp": "2027-01-01T04:00:02Z",
            "message": {
                "role": "assistant",
                "stopReason": "toolUse",
                "content": [
                    {
                        "type": "toolCall",
                        "id": "bash_pre",
                        "name": "bash",
                        "arguments": {"command": "mcp__agent_memory_recall"},
                    }
                ],
            },
        },
        {
            "type": "message",
            "id": "tr1",
            "timestamp": "2027-01-01T04:00:03Z",
            "message": {
                "role": "toolResult",
                "toolCallId": "bash_pre",
                "toolName": "bash",
                "isError": True,
                "content": [{"type": "text", "text": "error: missing required argument"}],
                "details": {
                    "toolCommands": [
                        {
                            "tool": "mcp__agent_memory_recall",
                            "mode": "execute",
                            "exitCode": 2,
                            "args": {},
                        },
                        {
                            "tool": "mcp__agent_memory_cite",
                            "mode": "execute",
                            "exitCode": 2,
                            "args": {},
                            "inner": None,
                        },
                        {
                            "tool": "mcp__agent_memory_recall",
                            "mode": "execute",
                            "exitCode": 1,
                            "args": {"query": "boom"},
                            "inner": {
                                "serverName": "agent-memory",
                                "mcpToolName": "recall",
                                "isError": True,
                            },
                        },
                    ]
                },
            },
        },
    ]
    transcript = write_jsonl(tmp_path / f"{sid}.jsonl", entries)
    records = OmpAdapter().from_transcript(transcript)
    tr = next(r for r in records if r.kind == "tool_result")
    assert tr.payload is not None
    cmds = tr.payload["tool_commands"]
    assert len(cmds) == 3
    assert cmds[0]["exit_code"] == 2
    assert cmds[0]["has_inner"] is False
    assert "mcp_server" not in cmds[0]
    assert cmds[1]["exit_code"] == 2
    assert cmds[1]["has_inner"] is False
    assert cmds[2]["exit_code"] == 1
    assert cmds[2]["has_inner"] is True
    assert cmds[2]["mcp_server"] == "agent-memory"
    assert cmds[2]["is_error"] is True


@pytest.mark.parametrize(
    ("stop_reason", "with_shutdown", "expected_closed_by", "expected_kind", "expected_status"),
    [
        ("aborted", False, "agent_end", "aborted", "cancelled"),
        ("error", False, "agent_end", "error", "error"),
        ("length", False, "agent_end", "length", None),
        ("custom_stop", False, "agent_end", "custom_stop", None),
        (None, False, "agent_end", "completed", "completed"),
        ("toolUse", True, "session_shutdown", "interrupted", "cancelled"),
    ],
)
def test_omp_transcript_stop_reasons_and_shutdown_outcomes(
    tmp_path,
    stop_reason,
    with_shutdown,
    expected_closed_by,
    expected_kind,
    expected_status,
):
    sid = f"s-stop-{stop_reason or 'none'}-{'shut' if with_shutdown else 'end'}"
    assistant_msg: dict[str, object] = {
        "role": "assistant",
        "content": (
            [{"type": "toolCall", "id": "tc-1", "name": "read", "arguments": {"path": "a.py"}}]
            if stop_reason == "toolUse"
            else [{"type": "text", "text": "partial reply"}]
        ),
        "timestamp": 1795575602000,
    }
    if stop_reason is not None:
        assistant_msg["stopReason"] = stop_reason
    if stop_reason == "error":
        assistant_msg["errorMessage"] = "upstream model failed"

    entries: list[dict[str, object]] = [
        {"type": "session", "version": 3, "id": sid, "timestamp": "2026-11-25T03:00:00Z"},
        {
            "type": "message",
            "id": "u1",
            "timestamp": "2026-11-25T03:00:01Z",
            "message": {
                "role": "user",
                "content": [{"type": "text", "text": "do work"}],
                "timestamp": 1795575601000,
            },
        },
        {
            "type": "message",
            "id": "a1",
            "timestamp": "2026-11-25T03:00:02Z",
            "message": assistant_msg,
        },
    ]
    if with_shutdown:
        entries.append(
            {
                "type": "custom",
                "id": "exit1",
                "timestamp": "2026-11-25T03:00:05Z",
                "customType": "session_exit",
                "data": {"kind": "exit"},
            }
        )

    path = write_jsonl(tmp_path / f"{sid}.jsonl", entries)
    records = OmpAdapter().from_transcript(path)
    r = by_key(records)
    outcome = r[("outcome", "turn:u1")]
    assert outcome.payload is not None
    assert outcome.payload["closed_by"] == expected_closed_by
    assert outcome.payload["result_kind"] == expected_kind
    if stop_reason is None:
        assert "stop_reason" not in outcome.payload
    else:
        assert outcome.payload["stop_reason"] == stop_reason
    if expected_status is None:
        assert "outcome_status" not in outcome.payload
    else:
        assert outcome.payload["outcome_status"] == expected_status
    if stop_reason == "error":
        assert outcome.content == "upstream model failed"
