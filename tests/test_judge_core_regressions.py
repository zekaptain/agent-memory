"""Synthetic regressions for judge accounting, calibration, provenance, and bounded work."""

from __future__ import annotations

import copy
import json
import re
from typing import Any

import pytest

from agent_memory import endpoints
from agent_memory.db import sql_literal
from agent_memory.judge import metrics, pipeline, report, triggers
from agent_memory.judge.backends.jev import DEFAULT_MODEL as JEV_DEFAULT_MODEL
from agent_memory.judge.drafter import draft_hash
from agent_memory.judge.provenance import Caller
from agent_memory.judge.questions import QUESTIONS_VERSION, TURN_QUESTIONS
from agent_memory.judge.store import RunStore
from agent_memory.judge.verdict import Verdict
from tests.test_judge import _rows, as_questions_version, synthetic_run


def _jev_answer_payload(questions: dict[str, Any]) -> dict[str, Any]:
    answers: dict[str, Any] = {}
    for qid, spec in questions.items():
        if spec["type"] == "noul":
            answers[qid] = {"type": "noul", "noul": 0.9}
        elif spec["type"] == "score":
            answers[qid] = {
                "type": "score",
                "probabilities": {"0": 0.1, "1": 0.8, "2": 0.1},
                "score": 1.0,
            }
        else:
            options = list(spec["criteria"])
            first = "none" if "none" in options else options[0]
            rest = 0.1 / max(1, len(options) - 1)
            answers[qid] = {
                "type": "choice",
                "probabilities": {o: (0.9 if o == first else rest) for o in options},
            }
    return answers


@pytest.mark.parametrize("first", ["draft", "decline", "failed"])
def test_the_turn_is_charged_only_to_first_persisted_verdict(
    live_cfg, live_client, monkeypatch, first
):
    run_id = f"turn-charge-{first}"
    backend_name = f"jev:{JEV_DEFAULT_MODEL}"
    store = RunStore(live_cfg, run_id)
    store.create({"questions_version": QUESTIONS_VERSION, "thresholds": {}})
    item0 = f"00000000-0000-0000-0000-0000000000{first[:2]}"
    item1 = f"00000001-0000-0000-0000-0000000000{first[:2]}"
    store.write_projection(item0, "PROJECTION 0 with SENTINEL_STATE_TEXT")
    store.write_projection(item1, "PROJECTION 1 with SENTINEL_STATE_TEXT")
    store.write_items(
        [
            {
                "item_id": item0,
                "project": "p",
                "stratum": "T0",
                "flags": ["T0"],
                "facts": {"tool_count": 1},
                "turn_event_id": "t0",
                "projection_hash": "h0",
                "split": "calibration",
            },
            {
                "item_id": item1,
                "project": "p",
                "stratum": "T3",
                "flags": ["T3"],
                "facts": {"tool_count": 1},
                "turn_event_id": "t1",
                "projection_hash": "h1",
                "split": "calibration",
            },
        ]
    )
    # Keep a completed item: a failure on a later item's first draft is retryable.
    store.write_jsonl(
        store.drafts_path,
        [
            {"item_id": item0, "drafter": "seed", "lesson": "Seed"},
            {"item_id": item1, "drafter": "a", "lesson": None if first == "decline" else "A"},
            {"item_id": item1, "drafter": "b", "lesson": "B"},
            {"item_id": item1, "drafter": "c", "lesson": None},
        ],
    )
    path = store.verdicts_path(backend_name)
    store.write_jsonl(
        path,
        [
            {
                "run_id": run_id,
                "item_id": item0,
                "backend": backend_name,
                "questions_version": QUESTIONS_VERSION,
                "projection_hash": "h0",
                "drafter": "seed",
                "draft_hash": draft_hash("Seed"),
                "has_draft": True,
                "declined": False,
                "answers": {},
                "latency_ms": 1.0,
                "cost_usd": 0.0,
                "action": "discard",
                "reasons": [],
                "thresholds": {},
            }
        ],
    )

    monkeypatch.setenv(endpoints.REMOTE_ENV, "1")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    fail_a = first == "failed"
    calls: list[tuple[bool, str]] = []

    def post(url, body, **kwargs):
        questions = body["questions"]
        asked_turn = "failed" in questions
        state = body["state"]
        calls.append((asked_turn, state))
        if fail_a and not asked_turn and state.endswith("DRAFT LESSON:\nA"):
            raise endpoints.HttpStatusError("http://x: HTTP 500", 500)
        n_q = len(questions)
        per_latency = 12.0 if asked_turn else 3.0
        per_cost = 0.003 if asked_turn else 0.001
        return (
            {
                "model": JEV_DEFAULT_MODEL,
                "answers": _jev_answer_payload(questions),
                "usage": {"cost": per_cost * n_q},
            },
            per_latency * n_q,
        )

    monkeypatch.setattr(endpoints, "post_json", post)
    written = pipeline.decide_items(live_cfg, run_id, ["jev"], store=store).written
    assert written == {backend_name: 2 if first == "failed" else 3}
    rows = [row for row in store.read_jsonl(path) if row["item_id"] == item1]
    assert [row["stage_a_reused"] for row in rows] == [False] + [True] * (len(rows) - 1)
    assert sum(asked_turn for asked_turn, _ in calls) == 1
    turn_ids = {q.id for q in TURN_QUESTIONS}
    for index, row in enumerate(rows):
        for key in turn_ids:
            assert row["answers"][key]["latency_ms"] == (0.0 if index else 12.0)
            assert row["answers"][key]["cost_usd"] == pytest.approx(0.0 if index else 0.003)
        draft_count = len(set(row["answers"]) - turn_ids)
        assert row["latency_ms"] == pytest.approx((0.0 if index else 72.0) + draft_count * 3.0)
        assert row["cost_usd"] == pytest.approx((0.0 if index else 0.018) + draft_count * 0.001)
        if row["declined"]:
            assert row["action"] == "discard"
            assert draft_count == 0

    # Real DuckDB decision events carry the corrected totals, distinct ids, and no private text.
    _, db_rows = live_client.query(
        "SELECT e.event_id::VARCHAR, e.content, CAST(e.payload AS JSON)::VARCHAR "
        "FROM events e JOIN sessions s USING (session_id) "
        f"WHERE e.kind = 'decision' AND s.harness_session_id = {sql_literal(f'judge-{run_id}')}"
    )
    assert len(db_rows) == len(rows)
    assert len({r[0] for r in db_rows}) == len(rows)
    by_drafter = {row["drafter"]: row for row in rows}
    for event_id, content, raw_payload in db_rows:
        payload_judge = json.loads(raw_payload)["judge"]
        matched = by_drafter[payload_judge["drafter"]]
        assert payload_judge["latency_ms"] == pytest.approx(matched["latency_ms"])
        assert payload_judge["cost_usd"] == pytest.approx(matched["cost_usd"])
        assert set(payload_judge["answers"]["failed"]) == {
            "value",
            "probabilities",
            "confidence",
            "method",
        }
        assert "SENTINEL_STATE_TEXT" not in raw_payload
        assert "SENTINEL_STATE_TEXT" not in content
        assert "lesson" not in payload_judge
        assert event_id

    # Retry the failed arm and add another arm; neither pays for the turn questions again.
    fail_a = False
    calls.clear()
    seen_ids = {r[0] for r in db_rows}
    store.write_jsonl(
        store.drafts_path, [{"item_id": item1, "drafter": "d", "lesson": "D"}], append=True
    )
    written = pipeline.decide_items(live_cfg, run_id, ["jev"], store=store).written
    assert written[backend_name] == (2 if len(rows) == 2 else 1)
    assert not any(asked_turn for asked_turn, _ in calls)
    resumed = store.read_jsonl(path)[-written[backend_name] :]
    assert all(row["stage_a_reused"] for row in resumed)
    _, all_db_rows = live_client.query(
        "SELECT e.event_id::VARCHAR, CAST(e.payload AS JSON)::VARCHAR "
        "FROM events e JOIN sessions s USING (session_id) "
        f"WHERE e.kind = 'decision' AND s.harness_session_id = {sql_literal(f'judge-{run_id}')}"
    )
    new_db_rows = [r for r in all_db_rows if r[0] not in seen_ids]
    assert len(new_db_rows) == written[backend_name]
    assert all(
        json.loads(raw)["judge"]["latency_ms"] == pytest.approx(18.0) for _, raw in new_db_rows
    )
    assert all(
        json.loads(raw)["judge"]["cost_usd"] == pytest.approx(0.006) for _, raw in new_db_rows
    )
    calls.clear()
    again = pipeline.decide_items(live_cfg, run_id, ["jev"], store=store)
    assert again.written == {backend_name: 0}
    assert calls == []


def test_frozen_report_cascade_absence_and_boundary_rounding(tmp_path):
    for missing in ("null", "gate", "backend"):
        store = synthetic_run(tmp_path / f"missing-{missing}")
        rules: dict[str, Any] = {"thresholds": {"failed": 0.99}, "gate": None}
        if missing == "gate":
            rules.pop("gate")
        frozen = {
            "frozen_at": "2026-01-01T00:00:00+00:00",
            "reference": "llm:ref",
            "backends": {} if missing == "backend" else {"rules": rules},
        }
        store.update_run(frozen=frozen)
        before = store.run_json.read_bytes()

        text = report.build_report(store)
        assert "### Cascade to" not in text
        assert "(3) cascade" not in text
        assert "(1) within" in text
        assert "## Held-out split (8 items)" in text
        if missing != "backend":
            assert "`rules`: failed ≥ 0.99" in text
            # All synthetic rules p(failed) <= 0.85, so 0.99 predicts no failures (6/12 = 0.500).
            assert "| rules | 12 | 0.500 |" in text
        assert store.run_json.read_bytes() == before

    overlap_store = synthetic_run(tmp_path / "no-overlap")
    held_out = {
        row["item_id"]
        for row in overlap_store.read_jsonl(overlap_store.items_path)
        if row["split"] == "held_out"
    }
    path = overlap_store.verdicts_path("rules")
    overlap_store.write_jsonl(
        path, [r for r in overlap_store.read_jsonl(path) if r["item_id"] in held_out]
    )
    text = report.build_report(overlap_store, freeze=True)
    assert overlap_store.read_run()["frozen"]["backends"]["rules"]["gate"] is None
    assert "### Cascade to" not in text
    assert "(3) cascade" not in text

    boundary_store = synthetic_run(tmp_path / "all-neg", n=1)
    boundary_path = boundary_store.verdicts_path("rules")
    rows = boundary_store.read_jsonl(boundary_path)
    rows[0]["answers"]["failed"]["probabilities"] = {"yes": 1.0, "no": 0.0}
    boundary_store.write_jsonl(boundary_path, rows)
    report.build_report(boundary_store, freeze=True)
    cut = boundary_store.read_run()["frozen"]["backends"]["rules"]["thresholds"]["failed"]
    assert cut > 1.0


@pytest.mark.parametrize("version", ["questions_v1", "questions_v2", "questions_v3"])
def test_existing_frozen_reports_keep_their_cuts_and_output(tmp_path, monkeypatch, version):
    store = synthetic_run(tmp_path, v1=version == "questions_v1")
    as_questions_version(store, version)
    monkeypatch.setattr(report, "utc_now_iso", lambda: "2026-01-01T00:00:00+00:00")
    expected = report.build_report(store, freeze=True)
    paths = [store.run_json, store.items_path, store.labels_path, store.verdicts_path("rules")]
    before = [path.read_bytes() for path in paths]

    assert report.build_report(store) == expected
    assert [path.read_bytes() for path in paths] == before

    # Mutating calibration labels after freezing must not alter frozen cuts or cascade gate.
    labels = store.read_jsonl(store.labels_path)
    for label in labels[:12]:
        label["failed"] = not label["failed"]
    store.write_jsonl(store.labels_path, labels)
    after = report.build_report(store)
    assert store.run_json.read_bytes() == before[0]
    assert expected.split("## Frozen thresholds", 1)[1] == after.split("## Frozen thresholds", 1)[1]


@pytest.mark.parametrize(
    ("probs", "labels", "expected"),
    [
        ([0.8, 0.9], [False, False], (1.0, 1.0)),
        ([0.1, 0.2], [True, True], (0.0, 1.0)),
        ([0.9, 0.9], [False, False], (1.0, 1.0)),
        ([0.1, 0.1], [True, True], (0.0, 1.0)),
        ([1.0, 1.0], [False, False], (1.01, 1.0)),
        ([0.0, 0.0], [True, True], (0.0, 1.0)),
        ([0.9, 0.9], [False, True], (0.5, 0.5)),
        ([0.1, 0.1], [False, True], (0.5, 0.5)),
        ([0.2, 0.6, 0.7, 0.9], [False, False, True, True], (0.65, 1.0)),
        ([], [], (0.5, 0.0)),
    ],
)
def test_best_threshold_includes_boundaries_and_keeps_ties(probs, labels, expected):
    assert metrics.best_threshold(probs, labels) == pytest.approx(expected)


def test_drafter_notes_exclude_stale_ratings_and_comparisons():
    rows: list[dict[str, Any]] = [
        {"drafter": name, "lesson": name.upper(), "latency_ms": 10.0, "cost_usd": 0.01}
        for name in ("a", "b")
    ]
    for change in ("text", "decline", "missing_hash", "added", "removed"):
        for preferred in ("a", "b", "same", "neither"):
            label = {
                "worth_remembering": False,
                "preferred": preferred,
                "drafts": {
                    row["drafter"]: {
                        "draft_hash": draft_hash(row["lesson"]),
                        "declined": False,
                        "grounded": True,
                        "faithful": True,
                        "generalizable": 1,
                        "enforced_by": "none",
                    }
                    for row in rows
                },
            }
            stale_rows, stale_label = copy.deepcopy(rows), copy.deepcopy(label)
            if change == "text":
                stale_rows[0]["lesson"] = "Rewritten A"
            elif change == "decline":
                stale_rows[0]["lesson"] = None
            elif change == "missing_hash":
                stale_label["drafts"]["a"].pop("draft_hash")
            elif change == "added":
                stale_rows.append({"drafter": "c", "lesson": "C"})
            else:
                stale_label["drafts"]["removed"] = {"draft_hash": draft_hash("Removed")}
            text = "\n".join(
                report.drafter_notes(
                    {"good": label, "stale": stale_label}, {"good": rows, "stale": stale_rows}
                )
            )
            assert "`preferred` is over the 1 item(s)" in text
            a = next(line for line in text.splitlines() if line.startswith("| a |"))
            cells = [cell.strip() for cell in a.split("|")[1:-1]]
            assert cells[1] == "2"  # Draft production/costs are not discarded with stale labels.
            assert cells[4] == ("2" if change in ("added", "removed") else "1")
            assert cells[-1] == "0.0200"
            if change == "decline":
                assert cells[3] == "1.00"  # Item-level worth_remembering remains valid.

    stale_only = {
        "preferred": "a",
        "drafts": {
            name: {"draft_hash": draft_hash("old"), "grounded": True, "faithful": True}
            for name in ("a", "b")
        },
    }
    stale_text = "\n".join(
        report.drafter_notes(
            {"i": stale_only},
            {"i": [{"drafter": name, "lesson": "new"} for name in ("a", "b")]},
        )
    )
    assert "Criterion 5" not in stale_text


def test_next_user_linking_is_linear_and_keeps_session_provenance():
    script = [
        ("user_msg", "First"),
        ("assistant_msg", "Work"),
        ("outcome", "completed"),
        *[("user_msg", "Background task completed. task_id: synthetic") for _ in range(30)],
        ("user_msg", "# Follow-up Instructions\nNo, fix it."),
        ("user_msg", "Interrupted"),
    ]
    rows = _rows("human", script) + _rows("agent", script)
    turns = triggers.segment_turns(rows, {"agent": Caller("agent", "worker", "parent")})
    for sid in ("human", "agent"):
        session = [turn for turn in turns if turn.session_id == sid]
        for index, turn in enumerate(session):
            later = next(
                (t.user_event for t in session[index + 1 :] if t.opener_provenance != "harness"),
                None,
            )
            assert turn.next_user is later
        assert session[0].closed_by == "outcome"
        assert session[0].next_provenance == "parent_agent"
        assert session[-1].next_user is None


def test_completed_resume_checks_expected_keys_only_once(tmp_path, monkeypatch):
    store = synthetic_run(tmp_path, n=5)
    defaults = {
        "failed": "no",
        "incomplete": "no",
        "category": "none",
        "generalizable": "1",
        "enforced": "none",
    }

    def post(url, body, **kwargs):
        prompt = body["messages"][-1]["content"]
        data = {
            qid: {"answer": defaults.get(qid, "yes"), "probability": 0.9}
            for qid in re.findall(r'- id "([^"]+)"', prompt)
        }
        return {"model": "m", "message": {"content": json.dumps(data)}}, 10.0

    monkeypatch.setattr(endpoints, "post_json", post)
    initial = pipeline.decide_items(
        store.cfg, store.run_id, ["llm:m"], store=store, record_events=False
    )
    assert initial.written == {"llm:m": 5}
    before = store.verdicts_path("llm:m").read_bytes()
    # Purge projections on disk so any projection read fails naturally.
    assert store.purge_projections() == 5

    def fail_on_http(*args, **kwargs):
        raise AssertionError("completed resume must not make model calls")

    monkeypatch.setattr(endpoints, "post_json", fail_on_http)
    resumed = pipeline.decide_items(
        store.cfg, store.run_id, ["llm:m"], store=store, record_events=False
    )
    assert resumed.written == {"llm:m": 0}
    assert resumed.failed == {"llm:m": 0}
    assert store.verdicts_path("llm:m").read_bytes() == before


def test_lazy_project_pairs_and_one_pass_paired_discrimination():
    for pairs_input, expected in (
        ([], None),
        ([(0.9, 0.1), (0.5, 0.5), (0.1, 0.9)], 0.5),
        ([(float("nan"), 0.5), (float("inf"), 0.5), (0.5, float("nan"))], pytest.approx(1 / 3)),
    ):
        assert metrics.paired_discrimination(iter(pairs_input)) == expected

    def scored_row(
        item_id: str, project: str, failed_label: bool | None, failed_p: float | None
    ) -> report.Scored:
        answers: dict[str, Any] = {}
        if failed_p is not None:
            answers["failed"] = {
                "value": "yes" if failed_p >= 0.5 else "no",
                "probabilities": {"yes": failed_p, "no": 1 - failed_p},
                "confidence": max(failed_p, 1 - failed_p),
                "method": "rules",
            }
        return report.Scored(
            item={"item_id": item_id, "project": project},
            label={"item_id": item_id, "failed": failed_label},
            verdict=Verdict({"item_id": item_id, "answers": answers}),
        )

    rows = [
        scored_row("p-none-label", "p", None, 0.95),
        scored_row("p-unanswered", "p", True, None),
        scored_row("p-f1", "p", True, 0.9),
        scored_row("p-c1", "p", False, 0.1),
        scored_row("q-f1", "q", True, 0.8),
        scored_row("p-f2", "p", True, 0.7),
        scored_row("p-c2", "p", False, 0.2),
        scored_row("q-c1", "q", False, 0.3),
    ]
    pairs = report._pairs(rows)
    assert iter(pairs) is pairs
    assert list(pairs) == [(0.9, 0.1), (0.9, 0.2), (0.7, 0.1), (0.7, 0.2), (0.8, 0.3)]
