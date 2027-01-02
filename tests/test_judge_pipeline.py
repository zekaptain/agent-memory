"""Judge pipeline against a running server: import, candidates, decide, decision events, CLI."""

from __future__ import annotations

import json
import os
import re
import shutil
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from agent_memory import endpoints
from agent_memory.adapters.droid import DroidAdapter
from agent_memory.capture import ids
from agent_memory.capture.pipeline import deliver
from agent_memory.capture.record import Record, SessionInfo
from agent_memory.cli import main
from agent_memory.config import Config
from agent_memory.db import MemoryServer, initialize_home, sql_literal
from agent_memory.judge import pipeline
from agent_memory.judge.drafter import Draft
from agent_memory.judge.lesson import Claim, Lesson
from agent_memory.judge.pipeline import (
    _session_ids_since,
    build_candidates,
    decide_items,
    import_sessions,
    purge_run,
)
from agent_memory.judge.provenance import HUMAN, SUMMARY_MIGRATION, session_agents, session_callers
from agent_memory.judge.store import JudgeError, RunStore, imports_log, sole_writer
from agent_memory.judge.triggers import candidates_from_turns, fetch_turn_events, segment_turns
from tests.conftest import FIXTURES
from tests.test_adapters import said, seen_by, write


@pytest.fixture(scope="module")
def sessions_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("sessions")
    project = root / "-Users-tester-code-demo"
    project.mkdir()
    shutil.copy(FIXTURES / "droid_session_judge.jsonl", project / "judge-session-1.jsonl")
    (project / "judge-session-1.settings.json").write_text("{}")
    return root


def test_import_candidates_decide_and_ledger_events(live_cfg, live_client, sessions_dir, capsys):
    first = import_sessions(live_cfg, sessions_dir)
    assert (first.files, first.skipped_files) == (1, 0)
    assert first.inserted > 0
    assert first.errors == []
    second = import_sessions(live_cfg, sessions_dir)
    assert (second.files, second.skipped_files) == (0, 1)  # unchanged file, skipped by mtime

    summary = build_candidates(live_cfg, "t1", n=4, seed=1, clean_share=0.25)
    assert summary.pool == {"T2": 1, "T1": 1, "T3": 1, "T4": 0, "T5": 0, "T0": 1}
    assert summary.chosen == summary.pool
    assert summary.pool_callers == {"human": 4, "agent": 0}
    assert summary.harness_turns == 0
    store = RunStore(live_cfg, "t1")
    assert store.read_run()["questions_version"] == "questions_v4"
    assert store.read_run()["labels_version"] == "labels_v4"
    items = store.read_jsonl(store.items_path)
    assert len(items) == 4
    assert {i["split"] for i in items} <= {"calibration", "held_out"}
    t3 = next(i for i in items if i["stratum"] == "T3")
    projection = store.read_projection(t3["item_id"])
    assert "TOOL RESULT (error): mem: memory.duckdb is locked" in projection
    assert "NEXT MESSAGE (human): No, that's wrong" in projection
    assert t3["flags"] == ["T3", "T4"]
    assert t3["facts"]["tools"] == ["Execute"]
    assert t3["facts"]["repeated_tool_error"] is True
    assert t3["facts"]["tool_error_count"] == 2
    assert t3["projection_hash"]
    assert t3["sidecar"]
    with pytest.raises(JudgeError, match="already has items"):
        build_candidates(live_cfg, "t1", n=4)

    assert decide_items(live_cfg, "t1", ["rules"]).written == {"rules": 4}
    verdicts = store.read_jsonl(store.verdicts_path("rules"))
    assert {v["item_id"] for v in verdicts} == {i["item_id"] for i in items}
    by_item = {v["item_id"]: v for v in verdicts}
    assert by_item[t3["item_id"]]["answers"]["failed"]["value"] == "yes"
    assert by_item[t3["item_id"]]["answers"]["category"]["value"] == "tool_misuse"
    assert "grounded" not in by_item[t3["item_id"]]["answers"]  # no drafts yet
    assert decide_items(live_cfg, "t1", ["rules"]).written == {"rules": 0}  # resumable

    _, rows = live_client.query(
        "SELECT e.content, CAST(e.payload AS JSON)::VARCHAR, s.agent_id, s.project, s.scope "
        "FROM events e JOIN sessions s USING (session_id) WHERE e.kind = 'decision'"
    )
    assert len(rows) == 4
    for content, payload, agent, project, scope in rows:
        assert (agent, project, scope) == ("judge", "judge-experiment", "judge")
        judge = json.loads(payload)["judge"]
        assert judge["run_id"] == "t1"
        assert judge["backend"] == "rules"
        assert judge["questions_version"] == "questions_v4"
        assert judge["projection_hash"]
        assert judge["action"] in {"write_lesson", "review", "discard"}
        assert set(judge["answers"]["failed"]) == {"value", "probabilities", "confidence", "method"}
        for text in (content, payload):
            assert "memory.duckdb is locked" not in text
            assert "No, that's wrong" not in text
    assert decide_items(live_cfg, "t1", ["rules"], record_events=False).written == {"rules": 0}

    # A draft arriving later supersedes the turn-only verdict for that item and adds a
    # second decision event; the other items stay as they were.
    error_line = next(line for line in projection.splitlines() if "TOOL RESULT (error):" in line)
    error_number = int(error_line.split("]", 1)[0].lstrip("["))
    lesson = Lesson(
        rule="Stop mem serve before using Execute to run mem migrate.",
        kind="tool_quirk",
        claims=[
            Claim(text="The mem command reported memory.duckdb is locked.", cited=(error_number,))
        ],
    )
    draft = Draft.from_lesson(
        t3["item_id"], lesson, drafter="ollama:m", model_snapshot="m", latency_ms=1.0
    )
    store.write_jsonl(
        store.drafts_path,
        [draft.to_dict()],
    )
    assert decide_items(live_cfg, "t1", ["rules"]).written == {"rules": 1}
    verdicts = store.read_jsonl(store.verdicts_path("rules"))
    assert len(verdicts) == 4
    redone = next(v for v in verdicts if v["item_id"] == t3["item_id"])
    assert redone["has_draft"] is True
    assert redone["answers"]["grounded"]["value"] == "yes"
    assert redone["claims"] == 1
    assert redone["answers"]["grounded.1"]["value"] == "yes"
    assert redone["answers"]["grounded"]["method"] == "min_over_claims"
    _, payloads = live_client.query(
        "SELECT CAST(payload AS JSON)::VARCHAR FROM events WHERE kind = 'decision'"
    )
    claim_decisions = [
        json.loads(row[0])["judge"]["answers"] for row in payloads if "grounded.1" in row[0]
    ]
    assert len(claim_decisions) == 1
    assert claim_decisions[0]["faithful.1"]["value"] == "yes"
    assert claim_decisions[0]["rule_supported"]["probabilities"] == {"yes": 0.5, "no": 0.5}
    assert all("The mem command reported memory.duckdb" not in row[0] for row in payloads)
    # The rules floor cannot tell whether a lesson is already enforced, so its p(none) sits
    # inside the band and the draft goes to review rather than straight to a write.
    assert redone["action"] == "review"
    assert any(r.startswith("enforced=0.60 within") for r in redone["reasons"])
    _, (count,) = live_client.query(
        "SELECT count(*) FROM events WHERE e.kind = 'decision'".replace("e.", "")
    )
    assert count[0] == 5
    assert decide_items(live_cfg, "t1", ["rules"]).written == {"rules": 0}

    # CLI status on the same run, then purge.
    code = main(
        [
            "--home",
            str(live_cfg.home),
            "--port",
            str(live_cfg.port),
            "judge",
            "status",
            "--run",
            "t1",
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "verdicts rules" in out
    assert "frozen" in out
    assert purge_run(live_cfg, "t1") == 4
    assert not store.projections_dir.exists()


def test_cli_refuses_default_home_and_remote_without_opt_in(live_cfg, capsys, monkeypatch):
    with monkeypatch.context() as mp:
        mp.delenv("AGENT_MEMORY_HOME", raising=False)
        code = main(["--home", "~/.agent-memory", "judge", "status", "--run", "x"])
        err = capsys.readouterr().err
        assert code == 1
        assert "refuses to run against the default home" in err

    with monkeypatch.context() as mp:
        mp.delenv("AGENT_MEMORY_JUDGE_ALLOW_REMOTE", raising=False)
        store = RunStore(live_cfg, "t2")
        store.create({"questions_version": "questions_v4"})
        store.write_projection("00000000-0000-0000-0000-000000000001", "state")
        store.write_jsonl(
            store.items_path,
            [
                {
                    "item_id": "00000000-0000-0000-0000-000000000001",
                    "stratum": "T0",
                    "flags": ["T0"],
                    "facts": {},
                    "turn_event_id": "t",
                    "projection_hash": "h",
                }
            ],
        )
        code = main(
            [
                "--home",
                str(live_cfg.home),
                "--port",
                str(live_cfg.port),
                "judge",
                "decide",
                "--run",
                "t2",
                "--backend",
                "jev",
            ]
        )
        err = capsys.readouterr().err
        assert code == 1
        assert "AGENT_MEMORY_JUDGE_ALLOW_REMOTE" in err


@pytest.mark.parametrize("command", ["decide", "live"])
def test_judge_requires_initialized_agent_before_work(tmp_path, capsys, command):
    from agent_memory import db
    from agent_memory.config import Config
    from agent_memory.smoke import free_port

    cfg = Config(home=tmp_path / "legacy-experiment", port=free_port())
    earlier = [m for m in db.available_migrations() if m.version < 5]
    db.initialize_home(cfg, migrations=earlier)
    store = RunStore(cfg, "legacy")
    store.create({"questions_version": "questions_v4", "frozen": {"synthetic": True}})
    before = store.run_json.read_bytes()
    # Simulate a server that was started by the pre-migration package.
    server = db.MemoryServer(cfg, export_interval_hours=0, migrations=earlier)
    server.start()
    try:
        args = ["--backend", "rules"]
        if command == "live":
            args += ["--since", "2026-01-01"]
        assert (
            main(
                [
                    "--home",
                    str(cfg.home),
                    "--port",
                    str(cfg.port),
                    "judge",
                    command,
                    "--run",
                    "legacy",
                    *args,
                ]
            )
            == 1
        )
        assert f"run mem --home {cfg.home} init" in capsys.readouterr().err
        assert store.run_json.read_bytes() == before
        assert not store.live_dir.exists()
    finally:
        server.stop()
    assert main(["--home", str(cfg.home), "init"]) == 0
    server = db.MemoryServer(cfg, export_interval_hours=0)
    server.start()
    try:
        assert decide_items(cfg, "legacy", ["rules"]).written == {"rules": 0}
    finally:
        server.stop()


def test_a_model_name_between_colons_is_not_printed_as_an_emoji(tmp_path, monkeypatch, capsys):
    """Rich reads `:dolphin:` as the name of an emoji, so `llm:dolphin:latest` used to reach
    the terminal as `llm`, a dolphin, and `latest`, in progress lines, warnings, and tables."""
    from tests.test_judge import synthetic_run

    monkeypatch.delenv("AGENT_MEMORY_HOME", raising=False)
    store = synthetic_run(tmp_path, n=2)
    drafts = store.read_jsonl(store.drafts_path)
    for row in drafts:
        row["drafter"] = "ollama:dolphin:latest"
    store.write_jsonl(store.drafts_path, drafts)
    defaults = {
        "failed": "no",
        "incomplete": "no",
        "category": "none",
        "generalizable": "1",
        "enforced": "none",
    }

    def post(url, body, **kwargs):
        prompt = body["messages"][-1]["content"]
        if "PROJECTION 1 " in prompt:
            raise endpoints.HttpStatusError("http://x: HTTP 500", 500)
        data = {
            qid: {"answer": defaults.get(qid, "yes"), "probability": 0.9}
            for qid in re.findall(r'- id "([^"]+)"', prompt)
        }
        return {"model": body["model"], "message": {"content": json.dumps(data)}}, 10.0

    monkeypatch.setattr(endpoints, "post_json", post)
    home = str(store.cfg.home)
    code = main(
        [
            "--home",
            home,
            "judge",
            "decide",
            "--run",
            "syn",
            "--backend",
            "llm:dolphin:latest",
            "--no-events",
        ]
    )
    out, err = capsys.readouterr()
    assert code == 1
    assert "llm:dolphin:latest" in out
    assert "llm:dolphin:latest" in err
    assert "🐬" not in out
    assert "🐬" not in err

    assert main(["--home", home, "judge", "status", "--run", "syn"]) == 0
    status_out, status_err = capsys.readouterr()
    assert "ollama:dolphin:latest" in status_out
    assert "🐬" not in status_out
    assert "🐬" not in status_err


def test_import_writes_what_the_ledger_accepts_and_retries_the_file(live_cfg, tmp_path):
    project = tmp_path / "-Users-tester-code-demo"
    project.mkdir()
    shutil.copy(FIXTURES / "droid_session_judge.jsonl", project / "judge-session-refused.jsonl")

    class RefusingAdapter(DroidAdapter):
        def from_transcript(self, path, **options):
            records = super().from_transcript(path, **options)
            refused = replace(
                records[0],
                kind="memory_write",
                source_key="refused",
                memory={"content": ""},
                observation=None,
            )
            return [*records, refused]

    first = import_sessions(live_cfg, tmp_path, adapter=RefusingAdapter())
    assert first.files == 0
    assert first.inserted > 0
    (error,) = first.errors
    assert "judge-session-refused.jsonl: 1 of" in error
    assert "no content" in error
    # The file was not logged as imported, so the next import reads it again.
    second = import_sessions(live_cfg, tmp_path)
    assert (second.files, second.skipped_files, second.inserted) == (1, 0, 0)
    assert second.errors == []


def test_concurrent_import_and_candidates_are_refused_at_once(live_cfg, sessions_dir):
    """Concurrent import_sessions and build_candidates on the same target are refused at once."""
    with (
        sole_writer(imports_log(live_cfg)),
        pytest.raises(JudgeError, match="another command is writing"),
    ):
        import_sessions(live_cfg, sessions_dir)
    assert import_sessions(live_cfg, sessions_dir).errors == []

    store = RunStore(live_cfg, "t-two-builders")
    with (
        sole_writer(store.items_path),
        pytest.raises(JudgeError, match="another command is writing"),
    ):
        build_candidates(live_cfg, "t-two-builders", n=4, seed=1)
    built = build_candidates(live_cfg, "t-two-builders", n=4, seed=1).items
    assert built == len(store.items()) > 0
    with pytest.raises(JudgeError, match="already has items"):
        build_candidates(live_cfg, "t-two-builders", n=4, seed=1)


def test_a_session_another_session_started_is_read_as_an_agents(live_cfg, live_client, tmp_path):
    # A subagent's session as Droid's hooks capture it: its start hook is the first to
    # write the session's row and names the session that called it.
    def start(session_id: str, *, keeps_caller: bool = True, **fields) -> Record:
        payload = {
            "session_id": session_id,
            "hook_event_name": "SessionStart",
            "source": "startup",
            "cwd": "/synthetic/callers",
            "permission_mode": "auto-high",
            **fields,
        }
        (record,) = DroidAdapter().from_hook(payload)
        if keeps_caller:
            return record
        # A row written before the adapter kept the caller in session metadata. The start's
        # event held it then too, in its payload.
        assert record.session is not None
        return replace(
            record, session=replace(record.session, metadata={"permission_mode": "auto-high"})
        )

    called = {"calling_session_id": "callers-parent"}
    project = tmp_path / "-synthetic-callers"
    project.mkdir()
    # An import made before the adapter kept the caller left the session's title in its row
    # and a line in the import log. The first entry of that transcript names the caller.
    before = {"type": "session_start", "id": "callers-before", "title": "Reviewer: Check it"}
    old = write(
        project / "callers-before.jsonl", [{**before, "callingSessionId": "callers-parent"}]
    )
    titled = SessionInfo(metadata={"title": before["title"]})
    records = [
        start("callers-spawned", **called),
        start("callers-earlier", keeps_caller=False, **called),
        start("callers-imported", keeps_caller=False, **called),
        start("callers-own"),
        Record("factory-droid", old.stem, "note", datetime.now(UTC), "n1", session=titled),
    ]
    written = deliver(live_cfg, records).written
    assert written is not None
    assert (written.sessions, written.events) == (5, 5)
    RunStore.write_jsonl(
        imports_log(live_cfg), [{"path": str(old), "mtime": old.stat().st_mtime}], append=True
    )
    # The judge imported the transcript of one of them. Its first entry names the caller
    # as well, and its title gives the caller's role, which no hook says.
    entries = [
        {
            "type": "session_start",
            "id": "callers-imported",
            "title": "Worker: Build the parser",
            "callingSessionId": "callers-parent",
        },
        {
            "type": "message",
            "id": "callers-imported-1",
            "timestamp": "2026-11-12T10:00:01Z",
            "message": {"role": "user", "content": [{"type": "text", "text": "Build it."}]},
        },
    ]
    (project / "callers-imported.jsonl").write_text(
        "".join(json.dumps(entry) + "\n" for entry in entries)
    )
    imported = import_sessions(live_cfg, tmp_path)
    assert (imported.files, imported.errors) == (1, [])

    callers = session_callers(live_cfg, live_client)
    roles = {
        "callers-spawned": None,
        "callers-earlier": None,
        "callers-imported": "worker",
        "callers-before": "reviewer",
    }
    for name, role in roles.items():
        caller = callers[ids.session_id("factory-droid", name)]
        assert (caller.kind, caller.role, caller.calling_session_id) == (
            "agent",
            role,
            "callers-parent",
        )
    assert callers[ids.session_id("factory-droid", "callers-own")] == HUMAN


def test_a_session_the_hooks_captured_gets_its_callers_role_from_its_import(
    live_cfg, live_client, tmp_path
):
    # As Droid's hooks capture a subagent's session. The start hook names the caller and no
    # title, the import at the end of a turn brings the title, and a later hook reports
    # again. The judge imported nothing, so its import log does not know the session.
    entries = [
        {
            "type": "session_start",
            "id": "roles-spawned",
            "title": "Explorer: Find the parser",
            "callingSessionId": "roles-parent",
        },
        said("p1", "user", "Find it.", "2026-11-13T10:00:01Z"),
        said("r1", "assistant", "Found.", "2026-11-13T10:00:02Z"),
    ]
    path = write(tmp_path / "roles-spawned.jsonl", entries)

    def hooked(event: str, **fields) -> list[Record]:
        payload = {"session_id": path.stem, "transcript_path": str(path), "cwd": "/synthetic"}
        return DroidAdapter().from_hook({**payload, "hook_event_name": event, **fields})

    for records in (
        hooked("SessionStart", source="startup", calling_session_id="roles-parent"),
        DroidAdapter().from_transcript(path),
        hooked("Notification", message="Droid is waiting."),
    ):
        assert deliver(live_cfg, records).written
    caller = session_callers(live_cfg, live_client)[ids.session_id("factory-droid", path.stem)]
    assert (caller.kind, caller.role, caller.calling_session_id) == (
        "agent",
        "explorer",
        "roles-parent",
    )


def test_a_server_started_before_the_summary_named_callers_is_refused_before_work(
    tmp_path, capsys, sessions_dir
):
    from agent_memory import db
    from agent_memory.config import Config
    from agent_memory.smoke import free_port

    cfg = Config(home=tmp_path / "older", port=free_port())
    earlier = [m for m in db.available_migrations() if m.version < SUMMARY_MIGRATION]
    db.initialize_home(cfg, migrations=earlier)
    server = db.MemoryServer(cfg, export_interval_hours=0, migrations=earlier)
    server.start()
    store = RunStore(cfg, "older")
    store.create({"questions_version": "questions_v4", "frozen": {"synthetic": True}})
    live = ["judge", "live", "--run", "older", "--since", "2026-01-01"]
    args = ["--home", str(cfg.home), "--port", str(cfg.port), *live]
    try:
        with db.MemoryClient.from_config(cfg) as client:
            with pytest.raises(JudgeError, match=f"mem --home {cfg.home} migrate"):
                build_candidates(cfg, "fresh")
            assert not RunStore(cfg, "fresh").exists()
            assert main([*args, "--sessions-dir", str(sessions_dir)]) == 1
            assert f"mem --home {cfg.home} migrate" in capsys.readouterr().err
            # Refused before the import: no transcript was read and no day was begun.
            assert client.query("SELECT count(*) FROM events")[1] == [(0,)]
            assert not store.live_dir.exists()
    finally:
        server.stop()


def test_judge_live_takes_the_sessions_that_began_since_not_the_rows_written_since(
    live_cfg, live_client, tmp_path
):
    # Hooks installed while a session is running: the first record the ledger gets of it is
    # today's turn, which dates its row, and its transcript then brings the turns of the
    # weeks before. Another session began today.
    now, step = datetime.now(UTC), timedelta(seconds=1)

    def turn(session: str, key: str, at: datetime) -> list[Record]:
        parts = [("user_msg", "Run it."), ("assistant_msg", "Done."), ("outcome", "completed")]
        return [
            Record(
                "factory-droid", session, kind, at + step * n, f"{key}-{kind}", content=text, seq=n
            )
            for n, (kind, text) in enumerate(parts)
        ]

    for records in (
        turn("since-running", "p9", now),
        turn("since-running", "p1", now - timedelta(days=30)),
        turn("since-new", "p1", now),
    ):
        assert deliver(live_cfg, records).written
    running, new = (ids.session_id("factory-droid", s) for s in ("since-running", "since-new"))
    store = RunStore(live_cfg, "since")
    store.create({"questions_version": "questions_v4", "frozen": {"synthetic": True}})
    (tmp_path / "none").mkdir()
    pipeline.live_step(
        live_cfg,
        "since",
        sessions_dir=tmp_path / "none",
        since=now - timedelta(hours=1),
        backends=["rules"],
        day="2026-11-13",
    )
    judged = {item["session_id"] for item in store.live_day("2026-11-13").items()}
    assert new in judged
    assert running not in judged
    # A turn carries its session's start as the summary has it, before the row's.
    _, rows = live_client.query(
        "SELECT started_at::VARCHAR, started_at < recorded_started_at FROM session_summary "
        f"WHERE session_id = {sql_literal(running)}"
    )
    [(began, earlier)] = rows
    assert earlier
    assert {
        started for _, _, started, _ in fetch_turn_events(live_client, session_ids=[running])
    } == {began}


def test_a_notice_only_the_user_saw_starts_no_turn(live_cfg, live_client, tmp_path):
    # Droid tells the user that the provider refused a request, in a message the agent is
    # not given, and the agent goes on. The import writes a note there, so the turn the
    # prompt began runs on to its outcome.
    refused = "The model provider declined this request again."
    entries = [
        {"type": "session_start", "id": "notice-turn", "timestamp": "2026-11-13T10:00:00Z"},
        said("p1", "user", "Run it.", "2026-11-13T10:00:01Z"),
        seen_by(said("n1", "user", refused, "2026-11-13T10:00:02Z"), "user_only"),
        said("r1", "assistant", "Done.", "2026-11-13T10:00:03Z"),
        {"type": "agent_turn_outcome", "turnId": "p1", "reason": "completed", "resultKind": "text"},
    ]
    records = DroidAdapter().from_transcript(write(tmp_path / "notice-turn.jsonl", entries))
    written = deliver(live_cfg, records).written
    assert written is not None
    assert written.events == 5
    sid = ids.session_id("factory-droid", "notice-turn")
    _, rows = live_client.query(
        f"SELECT kind, content FROM events WHERE session_id = {sql_literal(sid)} ORDER BY ts"
    )
    assert [tuple(row) for row in rows][1:4] == [
        ("user_msg", "Run it."),
        ("note", refused),
        ("assistant_msg", "Done."),
    ]
    (turn,) = segment_turns(fetch_turn_events(live_client, session_ids=[sid]))
    assert [event.kind for event in turn.events] == ["user_msg", "assistant_msg", "outcome"]
    assert (turn.closed_by, turn.next_user) == ("outcome", None)


def test_fetch_turn_events_reads_outcome_payload_signals(live_cfg, live_client):
    t0 = datetime(2026, 12, 12, 10, 0, tzinfo=UTC)
    omp_session = SessionInfo(project="demo")
    records = [
        Record(
            agent_id="oh-my-pi",
            harness_session_id="omp-outcomes-1",
            kind="session_start",
            ts=t0,
            source_key="start",
            role="harness",
            session=omp_session,
        ),
        # Turn 1: clean oh-my-pi turn (content="stop", result_kind="text", stop_reason="stop")
        Record(
            agent_id="oh-my-pi",
            harness_session_id="omp-outcomes-1",
            kind="user_msg",
            ts=t0 + timedelta(seconds=1),
            source_key="u1",
            role="user",
            content="Check git status.",
            session=omp_session,
        ),
        Record(
            agent_id="oh-my-pi",
            harness_session_id="omp-outcomes-1",
            kind="assistant_msg",
            ts=t0 + timedelta(seconds=2),
            source_key="a1",
            role="assistant",
            content="Clean working tree.",
            session=omp_session,
        ),
        Record(
            agent_id="oh-my-pi",
            harness_session_id="omp-outcomes-1",
            kind="outcome",
            ts=t0 + timedelta(seconds=3),
            source_key="turn:u1",
            role="harness",
            content="stop",
            payload={"closed_by": "session_stop", "result_kind": "text", "stop_reason": "stop"},
            session=omp_session,
        ),
        # Turn 2: aborted with free-form error text in content, structured stop_reason in payload
        Record(
            agent_id="oh-my-pi",
            harness_session_id="omp-outcomes-1",
            kind="user_msg",
            ts=t0 + timedelta(seconds=4),
            source_key="u2",
            role="user",
            content="Run the full benchmark.",
            session=omp_session,
        ),
        Record(
            agent_id="oh-my-pi",
            harness_session_id="omp-outcomes-1",
            kind="assistant_msg",
            ts=t0 + timedelta(seconds=5),
            source_key="a2",
            role="assistant",
            content="Starting benchmark.",
            session=omp_session,
        ),
        Record(
            agent_id="oh-my-pi",
            harness_session_id="omp-outcomes-1",
            kind="outcome",
            ts=t0 + timedelta(seconds=6),
            source_key="turn:u2",
            role="harness",
            content="Stopped by parent agent",
            payload={"closed_by": "agent_end", "result_kind": "aborted", "stop_reason": "aborted"},
            session=omp_session,
        ),
        # Turn 3: provider error with raw HTTP error message in content, structured payload
        Record(
            agent_id="oh-my-pi",
            harness_session_id="omp-outcomes-1",
            kind="user_msg",
            ts=t0 + timedelta(seconds=7),
            source_key="u3",
            role="user",
            content="Summarize the log.",
            session=omp_session,
        ),
        Record(
            agent_id="oh-my-pi",
            harness_session_id="omp-outcomes-1",
            kind="assistant_msg",
            ts=t0 + timedelta(seconds=8),
            source_key="a3",
            role="assistant",
            content="Reading log.",
            session=omp_session,
        ),
        Record(
            agent_id="oh-my-pi",
            harness_session_id="omp-outcomes-1",
            kind="outcome",
            ts=t0 + timedelta(seconds=9),
            source_key="turn:u3",
            role="harness",
            content="400 request exceeds context size",
            payload={"closed_by": "agent_end", "result_kind": "error", "stop_reason": "error"},
            session=omp_session,
        ),
    ]
    written = deliver(live_cfg, records).written
    assert written is not None
    assert written.events == len(records)
    sid = ids.session_id("oh-my-pi", "omp-outcomes-1")
    turns = segment_turns(fetch_turn_events(live_client, session_ids=[sid]))
    candidates = candidates_from_turns(turns)
    assert [(c.stratum, c.outcome_reason) for c in candidates] == [
        ("T0", "stop"),
        ("T1", "Stopped by parent agent"),
        ("T2", "400 request exceeds context size"),
    ]


def test_fetch_turn_events_build_candidates_and_session_ids_since_multi_harness(
    live_cfg, live_client
):
    t0 = datetime(2026, 12, 20, 15, 0, tzinfo=UTC)
    records = [
        # Unregistered future harness relying solely on canonical payload.outcome_status.
        Record(
            agent_id="amp",
            harness_session_id="amp-canon-1",
            kind="session_start",
            ts=t0,
            source_key="start",
            role="harness",
            session=SessionInfo(project="demo"),
        ),
        Record(
            agent_id="amp",
            harness_session_id="amp-canon-1",
            kind="user_msg",
            ts=t0 + timedelta(seconds=1),
            source_key="u1",
            role="user",
            content="Deploy service.",
            session=SessionInfo(project="demo"),
        ),
        Record(
            agent_id="amp",
            harness_session_id="amp-canon-1",
            kind="assistant_msg",
            ts=t0 + timedelta(seconds=2),
            source_key="a1",
            role="assistant",
            content="Starting deploy.",
            session=SessionInfo(project="demo"),
        ),
        Record(
            agent_id="amp",
            harness_session_id="amp-canon-1",
            kind="outcome",
            ts=t0 + timedelta(seconds=3),
            source_key="turn:u1",
            role="harness",
            content="custom_provider_503",
            payload={"outcome_status": "error"},
            session=SessionInfo(project="demo"),
        ),
        # oh-my-pi session with a human message "interrupted" (must NOT be dropped as harness).
        Record(
            agent_id="oh-my-pi",
            harness_session_id="omp-multi-1",
            kind="session_start",
            ts=t0 + timedelta(seconds=10),
            source_key="start",
            role="harness",
            session=SessionInfo(project="demo"),
        ),
        Record(
            agent_id="oh-my-pi",
            harness_session_id="omp-multi-1",
            kind="user_msg",
            ts=t0 + timedelta(seconds=11),
            source_key="u1",
            role="user",
            content="interrupted",
            session=SessionInfo(project="demo"),
        ),
        Record(
            agent_id="oh-my-pi",
            harness_session_id="omp-multi-1",
            kind="assistant_msg",
            ts=t0 + timedelta(seconds=12),
            source_key="a1",
            role="assistant",
            content="Resuming where we left off.",
            session=SessionInfo(project="demo"),
        ),
        Record(
            agent_id="oh-my-pi",
            harness_session_id="omp-multi-1",
            kind="outcome",
            ts=t0 + timedelta(seconds=13),
            source_key="turn:u1",
            role="harness",
            content="stop",
            payload={"outcome_status": "completed", "stop_reason": "stop", "result_kind": "text"},
            session=SessionInfo(project="demo"),
        ),
        # factory-droid session with "interrupted" (harness marker -> filtered out as non-candidate)
        # plus a normal human turn.
        Record(
            agent_id="factory-droid",
            harness_session_id="droid-multi-1",
            kind="session_start",
            ts=t0 + timedelta(seconds=20),
            source_key="start",
            role="harness",
            session=SessionInfo(project="demo"),
        ),
        Record(
            agent_id="factory-droid",
            harness_session_id="droid-multi-1",
            kind="user_msg",
            ts=t0 + timedelta(seconds=21),
            source_key="u1",
            role="user",
            content="interrupted",
            session=SessionInfo(project="demo"),
        ),
        Record(
            agent_id="factory-droid",
            harness_session_id="droid-multi-1",
            kind="assistant_msg",
            ts=t0 + timedelta(seconds=22),
            source_key="a1",
            role="assistant",
            content="Stopped.",
            session=SessionInfo(project="demo"),
        ),
        Record(
            agent_id="factory-droid",
            harness_session_id="droid-multi-1",
            kind="outcome",
            ts=t0 + timedelta(seconds=23),
            source_key="turn:u1",
            role="harness",
            content="cancelled",
            payload={"outcome_status": "cancelled"},
            session=SessionInfo(project="demo"),
        ),
        # System sessions (judge & admission) must be excluded from _session_ids_since by default.
        Record(
            agent_id="judge",
            harness_session_id="judge-sys-1",
            kind="session_start",
            ts=t0 + timedelta(seconds=30),
            source_key="start",
            role="harness",
            session=SessionInfo(project="demo"),
        ),
        Record(
            agent_id="admission",
            harness_session_id="admission-sys-1",
            kind="session_start",
            ts=t0 + timedelta(seconds=31),
            source_key="start",
            role="harness",
            session=SessionInfo(project="demo"),
        ),
    ]
    assert deliver(live_cfg, records).written is not None

    amp_sid = ids.session_id("amp", "amp-canon-1")
    omp_sid = ids.session_id("oh-my-pi", "omp-multi-1")
    droid_sid = ids.session_id("factory-droid", "droid-multi-1")
    judge_sid = ids.session_id("judge", "judge-sys-1")
    admission_sid = ids.session_id("admission", "admission-sys-1")

    # _session_ids_since picks up all non-system harnesses and excludes judge/admission.
    since_ids = set(_session_ids_since(live_client, t0))
    assert {amp_sid, omp_sid, droid_sid} <= since_ids
    assert judge_sid not in since_ids
    assert admission_sid not in since_ids
    assert set(_session_ids_since(live_client, t0, agent_ids=["oh-my-pi"])) == {omp_sid}

    # session_agents resolves agent_id cleanly.
    agents = session_agents(live_client, session_ids=[amp_sid, omp_sid, droid_sid])
    assert agents == {amp_sid: "amp", omp_sid: "oh-my-pi", droid_sid: "factory-droid"}

    # fetch_turn_events reads outcome_status end-to-end.
    amp_turns = segment_turns(
        fetch_turn_events(live_client, session_ids=[amp_sid]),
        agents=agents,
    )
    assert [(c.stratum, c.agent_id) for c in candidates_from_turns(amp_turns)] == [("T2", "amp")]

    # build_candidates wires session_agents into segment_turns so omp keeps "interrupted" while
    # factory-droid filters it out as a harness turn.
    build_candidates(
        live_cfg,
        "multi-harness-run",
        n=None,
        session_ids=[amp_sid, omp_sid, droid_sid],
    )
    items = RunStore(live_cfg, "multi-harness-run").items()
    by_agent = {(row["agent_id"], row["stratum"]) for row in items}
    assert by_agent == {("amp", "T2"), ("oh-my-pi", "T0")}


def test_cli_import_candidates_live_drafter_purge_and_bad_since(
    live_cfg, tmp_path, monkeypatch, capsys
):
    from tests.test_judge import lesson_reply

    monkeypatch.delenv("AGENT_MEMORY_HOME", raising=False)
    base = ["--home", str(live_cfg.home), "--port", str(live_cfg.port), "judge"]
    cli_sessions = tmp_path / "cli-sessions"
    project = cli_sessions / "-Users-tester-code-cli-demo"
    project.mkdir(parents=True)
    shutil.copy(FIXTURES / "droid_session_judge.jsonl", project / "cli-session-1.jsonl")

    # Bad --since fails with Typer BadParameter (exit code 2).
    code = main([*base, "import", "--sessions-dir", str(cli_sessions), "--since", "not-a-date"])
    err = capsys.readouterr().err
    assert code == 2
    assert "is not an ISO date or datetime" in err

    # Real `mem judge import` CLI.
    assert main([*base, "import", "--sessions-dir", str(cli_sessions)]) == 0
    out = capsys.readouterr().out
    assert "files imported" in out
    assert "rows inserted" in out

    # Real `mem judge candidates` CLI.
    assert main([*base, "candidates", "--run", "cli-e2e", "--n", "4", "--seed", "1"]) == 0
    out = capsys.readouterr().out
    assert "items," in out
    assert "session started by" in out
    store = RunStore(live_cfg, "cli-e2e")
    assert len(store.items()) == 4

    # Real `mem judge live --drafter` CLI on a frozen run with a fresh session.
    store.update_run(frozen={"frozen_at": "2026-01-01T00:00:00+00:00", "backends": {}})
    now = datetime.now(UTC)
    assert (
        deliver(
            live_cfg,
            [
                Record("factory-droid", "cli-live-1", "user_msg", now, "u1", content="Fix lock."),
                Record(
                    "factory-droid",
                    "cli-live-1",
                    "assistant_msg",
                    now + timedelta(seconds=1),
                    "a1",
                    content="Stopped mem serve first.",
                ),
                Record(
                    "factory-droid",
                    "cli-live-1",
                    "outcome",
                    now + timedelta(seconds=2),
                    "o1",
                    content="completed",
                ),
            ],
        ).written
        is not None
    )

    def post_draft(url, body, **kwargs):
        reply = json.dumps(lesson_reply("Stop mem serve before migrating.", cited=(1,)))
        return {"model": body["model"], "message": {"content": reply}}, 10.0

    monkeypatch.setattr(endpoints, "post_json", post_draft)
    empty_dir = tmp_path / "empty-live"
    empty_dir.mkdir()
    code = main(
        [
            *base,
            "live",
            "--run",
            "cli-e2e",
            "--since",
            (now - timedelta(minutes=5)).isoformat(),
            "--sessions-dir",
            str(empty_dir),
            "--drafter",
            "ollama:m",
            "--backend",
            "rules",
            "--day",
            "2026-12-25",
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "live day 2026-12-25:" in out
    day = store.live_day("2026-12-25")
    assert f"drafted {len(day.items())}" in out
    assert any(d["drafter"] == "ollama:m" for d in day.drafts())

    # Real `mem judge purge` CLI removes projections from both main run and live days.
    expected_removed = len(store.items()) + len(day.items())
    assert main([*base, "purge", "--run", "cli-e2e"]) == 0
    out = capsys.readouterr().out
    assert f"removed {expected_removed} projection file(s)" in out
    assert not store.projections_dir.exists()
    assert not day.projections_dir.exists()


def test_live_step_refuses_unfrozen_run_and_runs_drafters_when_frozen(
    live_cfg, tmp_path, monkeypatch
):
    from tests.test_judge import lesson_reply

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    unfrozen = RunStore(live_cfg, "live-unfrozen")
    unfrozen.create({"questions_version": "questions_v4"})
    with pytest.raises(JudgeError, match="thresholds are not frozen"):
        pipeline.live_step(
            live_cfg,
            "live-unfrozen",
            sessions_dir=empty_dir,
            since=datetime(2026, 1, 1, tzinfo=UTC),
            backends=["rules"],
            day="2026-12-26",
        )

    frozen = RunStore(live_cfg, "live-frozen-drafter")
    frozen.create({"questions_version": "questions_v4", "frozen": {"synthetic": True}})
    now = datetime.now(UTC)
    assert (
        deliver(
            live_cfg,
            [
                Record(
                    "factory-droid",
                    "live-draft-s1",
                    "user_msg",
                    now,
                    "u1",
                    content="Run migration safely.",
                ),
                Record(
                    "factory-droid",
                    "live-draft-s1",
                    "assistant_msg",
                    now + timedelta(seconds=1),
                    "a1",
                    content="Done.",
                ),
                Record(
                    "factory-droid",
                    "live-draft-s1",
                    "outcome",
                    now + timedelta(seconds=2),
                    "o1",
                    content="completed",
                ),
            ],
        ).written
        is not None
    )

    def post_draft(url, body, **kwargs):
        reply = json.dumps(lesson_reply("Check active server before migrate.", cited=(1,)))
        return {"model": body["model"], "message": {"content": reply}}, 8.0

    monkeypatch.setattr(endpoints, "post_json", post_draft)
    summary = pipeline.live_step(
        live_cfg,
        "live-frozen-drafter",
        sessions_dir=empty_dir,
        since=now - timedelta(minutes=5),
        backends=["rules"],
        drafter_specs=["ollama:m"],
        day="2026-12-26",
    )
    assert summary.drafted >= 1
    assert summary.failed == 0
    child = frozen.live_day("2026-12-26")
    assert all(v["has_draft"] is True for v in child.verdicts("rules"))


def test_import_sessions_filters_skips_invalid_and_enforces_limit(live_cfg, tmp_path):
    with pytest.raises(JudgeError, match="is not a directory"):
        import_sessions(live_cfg, tmp_path / "does-not-exist")

    root = tmp_path / "batch-sessions"
    proj_a = root / "-Users-tester-code-proj-a"
    proj_b = root / "-Users-tester-code-proj-b"
    proj_a.mkdir(parents=True)
    proj_b.mkdir(parents=True)

    def make_transcript(path, session_id: str, ts: str):
        entries = [
            {"type": "session_start", "id": session_id, "timestamp": ts},
            said("u1", "user", "Run checks.", ts),
            said("a1", "assistant", "Checks passed.", ts),
            {
                "type": "agent_turn_outcome",
                "turnId": "u1",
                "reason": "completed",
                "resultKind": "text",
            },
        ]
        write(path, entries)

    old_file = proj_a / "old.jsonl"
    new_file = proj_a / "new.jsonl"
    other_file = proj_b / "other.jsonl"
    empty_file = proj_a / "empty.jsonl"
    unsupported_file = proj_a / "unsupported.jsonl"

    make_transcript(old_file, "filter-old", "2024-01-01T10:00:00Z")
    make_transcript(new_file, "filter-new", "2026-06-01T10:00:00Z")
    make_transcript(other_file, "filter-other", "2026-06-01T10:00:00Z")
    empty_file.write_text("", encoding="utf-8")
    unsupported_file.write_text('{"type": "not_a_droid_transcript"}\n', encoding="utf-8")

    old_ts = datetime(2024, 1, 2, tzinfo=UTC).timestamp()
    new_ts = datetime(2026, 6, 2, tzinfo=UTC).timestamp()
    os.utime(old_file, (old_ts, old_ts))
    for path in (new_file, other_file, empty_file, unsupported_file):
        os.utime(path, (new_ts, new_ts))

    filtered = import_sessions(
        live_cfg,
        root,
        project="-Users-tester-code-proj-a",
        since=datetime(2025, 1, 1, tzinfo=UTC),
    )
    assert filtered.files == 1
    assert filtered.skipped_files == 2  # empty + unsupported
    assert filtered.errors == []

    # Two valid unimported files remain (old_file and other_file); limit=1 stops after one.
    capped = import_sessions(live_cfg, root, limit=1)
    assert capped.files == 1
    assert capped.errors == []


def test_decide_spools_decision_events_and_warns_when_ledger_goes_down(tmp_path, monkeypatch):
    from agent_memory.smoke import free_port

    cfg = Config(home=tmp_path / "spool-exp", port=free_port())
    initialize_home(cfg)
    server = MemoryServer(cfg, export_interval_hours=0)
    server.start()
    try:
        store = RunStore(cfg, "spool-run")
        store.create({"questions_version": "questions_v4", "thresholds": {}})
        item_id = "00000000-0000-0000-0000-000000000099"
        store.write_projection(item_id, "PROJECTION 0 with SENTINEL_STATE_TEXT")
        store.write_items(
            [
                {
                    "item_id": item_id,
                    "project": "p",
                    "stratum": "T0",
                    "flags": ["T0"],
                    "facts": {"tool_count": 0},
                    "turn_event_id": "t0",
                    "projection_hash": "h0",
                    "split": "calibration",
                }
            ]
        )
        defaults = {
            "failed": "no",
            "incomplete": "no",
            "category": "none",
            "generalizable": "1",
            "enforced": "none",
        }
        stopped_server = False

        def post_and_stop(url, body, **kwargs):
            nonlocal stopped_server
            if not stopped_server:
                stopped_server = True
                server.stop()
            prompt = body["messages"][-1]["content"]
            data = {
                qid: {"answer": defaults.get(qid, "yes"), "probability": 0.9}
                for qid in re.findall(r'- id "([^"]+)"', prompt)
            }
            return {"model": "m", "message": {"content": json.dumps(data)}}, 10.0

        monkeypatch.setattr(endpoints, "post_json", post_and_stop)
        warnings: list[str] = []
        summary = decide_items(
            cfg, "spool-run", ["llm:m"], store=store, record_events=True, warn=warnings.append
        )
        assert summary.written == {"llm:m": 1}
        assert len(store.verdicts("llm:m")) == 1
        assert any("ledger unavailable; 1 decision event(s) spooled" in w for w in warnings)
        assert list(cfg.spool_dir.rglob("*.jsonl"))
    finally:
        server.stop()


def test_blob_backed_user_message_is_completed_for_segmentation_and_projection(
    live_cfg, live_client
):
    t0 = datetime(2026, 12, 22, 12, 0, tzinfo=UTC)
    padding = "x" * 17_000
    long_user_msg = (
        f"<system-reminder>{padding}</system-reminder>\n"
        "HUMAN_REQUEST_AFTER_4K_BLOB: fix the migration lock."
    )
    records = [
        Record(
            agent_id="factory-droid",
            harness_session_id="blob-user-1",
            kind="session_start",
            ts=t0,
            source_key="start",
            role="harness",
            session=SessionInfo(project="blob-demo"),
        ),
        Record(
            agent_id="factory-droid",
            harness_session_id="blob-user-1",
            kind="user_msg",
            ts=t0 + timedelta(seconds=1),
            source_key="u1",
            role="user",
            content=long_user_msg,
            session=SessionInfo(project="blob-demo"),
        ),
        Record(
            agent_id="factory-droid",
            harness_session_id="blob-user-1",
            kind="assistant_msg",
            ts=t0 + timedelta(seconds=2),
            source_key="a1",
            role="assistant",
            content="Fixed the lock.",
            session=SessionInfo(project="blob-demo"),
        ),
        Record(
            agent_id="factory-droid",
            harness_session_id="blob-user-1",
            kind="outcome",
            ts=t0 + timedelta(seconds=3),
            source_key="o1",
            role="harness",
            content="completed",
            session=SessionInfo(project="blob-demo"),
        ),
    ]
    assert deliver(live_cfg, records).written is not None
    sid = ids.session_id("factory-droid", "blob-user-1")
    _, check_rows = live_client.query(
        "SELECT truncated, blob_ref FROM events "
        f"WHERE session_id = {sql_literal(sid)} AND kind = 'user_msg'"
    )
    [(truncated, blob_ref)] = check_rows
    assert truncated is True
    assert blob_ref

    summary = build_candidates(live_cfg, "blob-complete", n=None, session_ids=[sid])
    assert summary.harness_turns == 0
    assert summary.items == 1
    store = RunStore(live_cfg, "blob-complete")
    (item,) = store.items()
    projection = store.read_projection(item["item_id"])
    assert "HUMAN_REQUEST_AFTER_4K_BLOB: fix the migration lock." in projection
