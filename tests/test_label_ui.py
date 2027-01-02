"""Label controller, blinding, protocol, cache, and real plain entry point regressions."""

from __future__ import annotations

import errno
import fcntl
import io
import json
import os
import pty
import select
import stat
import struct
import subprocess
import sys
import termios
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import pytest

from agent_memory.judge import label_build, label_controller, label_frontend
from agent_memory.judge.label_controller import Action, LabelController, Screen
from agent_memory.judge.label_frontend import PlainFrontend, encode_frame, read_action
from agent_memory.judge.label_questions import GUIDE, display_safe
from agent_memory.judge.labeling import SLOTS, missing_steps, order_drafts
from agent_memory.judge.report import build_report
from agent_memory.judge.store import JudgeError
from tests.support import Terminal
from tests.test_judge import structured_draft, synthetic_run


def fresh(tmp_path: Path, n: int = 2, *, two: bool = True):
    store = synthetic_run(tmp_path, n=n)
    store.labels_path.unlink()
    if two:
        store.write_jsonl(
            store.drafts_path,
            [
                {
                    "item_id": item["item_id"],
                    "drafter": "PRIVATE_DRAFTER",
                    "lesson": "Literal [bold]x [/dim] 界 café",
                    "cited": [1, 9],
                    "probabilities": {"secret": 0.987654321},
                }
                for item in store.read_jsonl(store.items_path)
            ],
            append=True,
        )
    for item in store.read_jsonl(store.items_path):
        store.write_projection(
            item["item_id"],
            "Coding-agent turn.\n[1] REQUEST (human): Run tests\n"
            "[2] TOOL RESULT (error): 3 failed\n[3] OUTCOME: cancelled",
        )
    return store


def answer(controller: LabelController, value: str):
    controller.apply(Action("answer", value))


def to_summary(controller: LabelController):
    while controller.step != "summary":
        screen = controller.screen()
        step = controller.step
        if step == "note":
            value = "continue"
        elif step in ("failed", "worth_remembering"):
            value = "n"
        else:
            value = screen.selected
        answer(controller, value)


def test_blinded_protocol_and_literal_evidence(tmp_path):
    store = fresh(tmp_path, 1)
    controller = LabelController(store)
    frames = []
    while controller.step != "summary":
        screen = controller.screen()
        frames.append(screen.payload())
        value = "continue" if controller.step == "note" else screen.options[0].id
        answer(controller, value)
    frames.append(controller.screen().payload())
    boundary = json.dumps(frames, ensure_ascii=False)
    for hidden in (
        "PRIVATE_DRAFTER",
        "ollama:m",
        "llm:ref",
        "probabilities",
        "0.987654321",
        "drafter",
        "backend",
        "draft_hash",
        "verdict",
        "slot_mapping",
    ):
        assert hidden not in boundary
    assert "Literal [bold]x [/dim] 界 café" in boundary
    assert "Missing citations: [9]" in boundary
    assert {frame["subject"] for frame in frames} >= {
        "Turn",
        "Draft A",
        "Draft B",
        "Compare drafts",
        "Notes",
        "Summary",
    }
    assert "Project documentation" in boundary
    assert "project_docs" not in boundary
    assert "Unclear" in boundary
    assert "Incomplete" in boundary
    assert "parent agent" in GUIDE
    assert "Grounded" in GUIDE
    assert "Faithful" in GUIDE


def test_back_comparison_highlights_and_branch_cleanup(tmp_path):
    controller = LabelController(fresh(tmp_path, 1))
    answer(controller, "y")
    answer(controller, "2")
    answer(controller, "y")
    answer(controller, "3")
    controller.apply(Action("back"))
    assert controller.step == "lesson_kind"
    assert controller.screen().selected == "3"
    controller.apply(Action("back"))
    answer(controller, "n")
    assert "lesson_kind" not in controller.answers
    controller.apply(Action("back"))
    controller.apply(Action("back"))
    controller.apply(Action("back"))
    assert controller.step == "failed"
    assert controller.screen().selected == "y"
    answer(controller, "i")
    assert "category" not in controller.answers
    answer(controller, "n")
    while controller.step != "preferred":
        answer(controller, controller.screen().options[-1].id)
    controller.apply(Action("back"))
    assert controller.step == "B.store_exact"
    assert controller.screen().selected == "u"
    controller.apply(Action("back"))
    assert controller.step == "B.enforced_by"
    assert controller.screen().selected == "4"
    answer(controller, "1")
    answer(controller, "n")
    answer(controller, "b")  # Option B is distinct from the Back action.
    controller.apply(Action("back"))
    assert controller.step == "preferred"
    assert controller.screen().selected == "b"
    answer(controller, "a")
    answer(controller, "continue")
    answer(controller, "save")
    row = controller.store.read_jsonl(controller.store.labels_path)[0]
    assert (row["failed"], row["incomplete"], row["category"]) == (None, True, None)
    assert row["lesson_kind"] is None
    assert row["preferred"] == controller.drafts[0].drafter


def test_notes_are_literal_and_tabs_never_reach_a_screen(tmp_path):
    for idx, value in enumerate(("q", "b", "p", "s", "?", "[bold]note [/dim]")):
        controller = LabelController(fresh(tmp_path / f"literal-{idx}", 1, two=False))
        to_summary(controller)
        controller.apply(Action("back"))
        controller.apply(Action("note", value))
        assert controller.screen().selected == "continue"
        answer(controller, "continue")
        answer(controller, "save")
        row = controller.store.read_jsonl(controller.store.labels_path)[0]
        assert row["note"] == value

    store = fresh(tmp_path / "tab", 1, two=False)
    controller = LabelController(store)
    to_summary(controller)
    controller.apply(Action("back"))
    plain = PlainFrontend(io.StringIO("1\nseen\tin plain mode\n"), io.StringIO())
    typed = plain.exchange(controller.screen())
    assert typed == Action("note", "seen in plain mode")
    controller.apply(typed)
    answer(controller, "continue")
    answer(controller, "save")

    # A note saved by an earlier version can hold a tab, and the Go helper refuses a
    # screen whose note is not one clean line.
    (row,) = store.read_jsonl(store.labels_path)
    store.write_jsonl(store.labels_path, [{**row, "note": "kept\tfrom before"}])
    review = LabelController(store, item_ids=[row["item_id"]], review=True)
    answer(review, "redo")
    assert review.screen().note == "kept from before"
    to_summary(review)
    answer(review, "save")
    assert store.read_jsonl(store.labels_path)[0]["note"] == "kept\tfrom before"


def test_save_failure_retry_and_redo_preserve_earlier_items(tmp_path, monkeypatch):
    store = fresh(tmp_path, 3, two=False)
    controller = LabelController(store)
    to_summary(controller)
    assert controller.labeled == 0
    assert not store.labels_path.exists()
    answer(controller, "save")
    saved = store.labels_path.read_bytes()
    assert controller.screen().notice == "Saved."
    to_summary(controller)

    def fail(fd):
        raise OSError("PRIVATE_CONTENT must not reach output")

    with monkeypatch.context() as patch:
        # The disk gives out while the new labels are written beside the old ones.
        patch.setattr(os, "fsync", fail)
        answer(controller, "save")
    assert controller.step == "summary"
    assert controller.labeled == 1
    assert "Save failed" in controller.screen().notice
    assert "Saved" not in controller.screen().notice
    assert "PRIVATE_CONTENT" not in controller.screen().notice
    assert store.labels_path.read_bytes() == saved
    assert not list(store.root.glob(".labels*"))
    controller.apply(Action("redo"))
    assert controller.step == "failed"
    to_summary(controller)
    answer(controller, "save")
    controller.apply(Action("quit"))
    assert len(store.read_jsonl(store.labels_path)) == 2
    assert (controller.summary().labeled, controller.summary().remaining) == (2, 1)
    assert stat.S_IMODE(store.labels_path.stat().st_mode) == 0o600
    # Lost acknowledgement/next launch still finds committed items, never duplicates.
    resumed = LabelController(store)
    assert len(resumed.todo) == 1


def test_concurrent_sittings_keep_disjoint_saves_skip_completed_and_refuse_clashes(tmp_path):
    """Disjoint sittings keep each other's saves, skip items completed meanwhile, and refuse
    same-item initial or relabel clashes."""
    disjoint_store = fresh(tmp_path / "disjoint", 3, two=False)
    first_id, second_id, _ = (
        item["item_id"] for item in disjoint_store.read_jsonl(disjoint_store.items_path)
    )
    first = LabelController(disjoint_store, item_ids=[first_id])
    second = LabelController(disjoint_store, item_ids=[second_id])
    to_summary(first)
    answer(first, "save")
    to_summary(second)
    answer(second, "save")
    assert [row["item_id"] for row in disjoint_store.read_jsonl(disjoint_store.labels_path)] == [
        first_id,
        second_id,
    ]
    assert second.summary().remaining == 1
    assert len(LabelController(disjoint_store).todo) == 1

    clash_store = fresh(tmp_path / "clash", 1, two=False)
    clash_a, clash_b = LabelController(clash_store), LabelController(clash_store)
    to_summary(clash_a)
    answer(clash_a, "save")
    saved = clash_store.labels_path.read_bytes()
    to_summary(clash_b)
    with pytest.raises(JudgeError, match="Another sitting has saved"):
        answer(clash_b, "save")
    assert clash_store.labels_path.read_bytes() == saved
    assert clash_b.labeled == 0

    relabel_store = fresh(tmp_path / "relabel", 1, two=False)
    opening = LabelController(relabel_store)
    to_summary(opening)
    answer(opening, "save")
    item_id = relabel_store.read_jsonl(relabel_store.labels_path)[0]["item_id"]
    relabel_a = LabelController(relabel_store, item_ids=[item_id])
    relabel_b = LabelController(relabel_store, item_ids=[item_id])
    answer(relabel_a, "y")  # The first relabel changes `failed`, which goes into the edit history.
    to_summary(relabel_a)
    answer(relabel_a, "save")
    relabel_saved = relabel_store.labels_path.read_bytes()
    # The edit history keeps the answer the relabel replaced.
    assert (
        relabel_store.read_jsonl(relabel_store.labels_path)[0]["history"][0]["changed"]["failed"]
        is False
    )
    to_summary(relabel_b)
    with pytest.raises(JudgeError, match="Another sitting has saved"):
        answer(relabel_b, "save")
    assert relabel_store.labels_path.read_bytes() == relabel_saved

    skip_store = fresh(tmp_path / "skip-completed", 3, two=False)
    mine = LabelController(skip_store)
    first_id, theirs_id, last_id = (item["item_id"] for item in mine.todo)
    theirs = LabelController(skip_store, item_ids=[theirs_id])
    to_summary(theirs)
    answer(theirs, "save")
    kept = skip_store.labels()[theirs_id]
    to_summary(mine)
    answer(mine, "save")
    assert mine.item["item_id"] == last_id
    assert mine.step != "summary"
    assert "Saved." in mine.screen().notice
    assert "another sitting labeled" in mine.screen().notice
    to_summary(mine)
    answer(mine, "save")
    assert mine.done
    assert (mine.labeled, mine.skipped, mine.summary().remaining) == (2, 0, 0)
    assert skip_store.labels()[theirs_id] == kept
    assert list(skip_store.labels()) == [theirs_id, first_id, last_id]


def test_backfill_declines_review_history_and_reports(tmp_path):
    store = synthetic_run(tmp_path, n=4)
    items = store.read_jsonl(store.items_path)
    ids = [item["item_id"] for item in items]
    items[2]["facts"]["tool_error_count"] = 1
    store.write_jsonl(store.items_path, items)
    store.write_jsonl(
        store.drafts_path,
        [
            {"item_id": ids[0], "drafter": "second", "lesson": "Second.", "cited": [1]},
            {"item_id": ids[1], "drafter": "second", "lesson": None},
        ],
        append=True,
    )
    controller = LabelController(store, seed=5)
    asked = []
    while not controller.done:
        asked.append(controller.step)
        if controller.step == "summary":
            value = "save"
        elif controller.step == "preferred":
            value = "same"
        else:
            value = controller.screen().options[0].id
        answer(controller, value)
    assert asked.count("preferred") == 2
    assert "failed" not in asked
    assert len(asked) == 12  # 6 new draft + 2 compare + 1 error + 3 saves.
    assert (controller.summary().labeled, controller.summary().changed) == (3, 0)
    rows = {row["item_id"]: row for row in store.read_jsonl(store.labels_path)}
    assert rows[ids[1]]["drafts"]["second"]["declined"]
    assert rows[ids[0]]["drafts"]["ollama:m"]["grounded"] is False
    for item_id, row in rows.items():
        assert not missing_steps(
            row, order_drafts(item_id, store.drafts_by_item()[item_id], 5), False
        )
    assert LabelController(store).done
    review = LabelController(store, item_ids=[ids[3]], review=True)
    assert review.step == "review"
    answer(review, "keep")
    assert review.labeled == 0
    review = LabelController(store, item_ids=[ids[3]], review=True)
    answer(review, "redo")
    assert review.screen().selected == "y"
    to_summary(review)
    answer(review, "save")
    row = store.read_jsonl(store.labels_path)[3]
    assert row["history"][0]["changed"] == {
        "failed": True,
        "category": "tool_misuse",
        "worth_remembering": True,
        "lesson_kind": "process",
    }
    assert row["labeled_at"] == "2026-01-01T00:00:00+00:00"
    assert "4 value(s) changed on 1 item(s)" in build_report(store)


def test_controller_invalid_actions_skip_quit_and_note_validation(tmp_path):
    controller = LabelController(fresh(tmp_path, 3))
    for invalid in (Action("back"), Action("redo"), Action("answer", "bad"), Action("unknown")):
        with pytest.raises(JudgeError):
            controller.apply(invalid)
    controller.apply(Action("skip"))
    controller.apply(Action("quit"))
    assert controller.done
    with pytest.raises(JudgeError, match="this sitting has ended"):
        controller.screen()
    assert controller.summary().skipped == 1
    assert not controller.store.labels_path.exists()
    controller = LabelController(controller.store)
    to_summary(controller)
    controller.apply(Action("back"))
    for invalid in ("\x1b[2J", "two\nlines", "tab\there", "界" * 1400, "\u202eevil", "\ud800"):
        with pytest.raises(JudgeError):
            controller.apply(Action("note", invalid))
    with pytest.raises(JudgeError):
        controller.apply(Action("answer", "edit"))


def frame(**overrides):
    return encode_frame(
        {
            "version": 2,
            "request_id": 3,
            "type": "action",
            "action": "answer",
            "value": "y",
            **overrides,
        }
    )


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"{}",
        b"not json\n",
        frame(version=1),
        frame(version=True),
        frame(request_id=2),
        frame(request_id=True),
        frame(action="evil"),
        frame(value=2),
        frame(extra="hidden"),
        b'{"version":1,"version":1}\n',
        b"\xff\n",
        b"[]\n",
        b"[" * 2000 + b"]" * 2000 + b"\n",
        frame().replace(b'"y"', b'"\\ud800"'),
    ],
)
def test_reject_protocol_without_echoing_payload(data):
    with pytest.raises(JudgeError) as error:
        read_action(io.BytesIO(data), 3)
    assert "not json" not in str(error.value)


def test_frame_limit_and_one_action_per_request():
    assert read_action(io.BytesIO(frame()), 3) == Action("answer", "y")
    with pytest.raises(JudgeError, match="limit"):
        encode_frame({"text": "x" * label_build.MAX_FRAME})
    with pytest.raises(JudgeError, match="size"):
        read_action(io.BytesIO(b"x" * (label_build.MAX_FRAME + 1) + b"\n"), 3)


def test_plain_commands_notes_brackets_and_control_safety(tmp_path):
    controller = LabelController(fresh(tmp_path, 1, two=False))
    out = io.StringIO()
    plain = PlainFrontend(io.StringIO("evidence\nhelp\ninvalid\n" + "9" * 5000 + "\n2\n"), out)
    assert plain.exchange(controller.screen()) == Action("answer", "n")
    assert "Labeling guide" in out.getvalue()
    assert "\x1b" not in out.getvalue()
    # The words a labeler reads are the glossary's: a sitting, no "author" for what wrote a
    # draft, and no bare "review". The guide cannot say "drafter": that word must not reach
    # the helper at all.
    assert "\nLabel | Item 1 of 1 | " in out.getvalue()
    assert "Which model wrote a draft is hidden" in out.getvalue()
    assert "Skip leaves it for another sitting." in out.getvalue()
    to_summary(controller)
    controller.apply(Action("back"))
    plain = PlainFrontend(io.StringIO("1\nq\n"), out)
    assert plain.exchange(controller.screen()) == Action("note", "q")
    plain = PlainFrontend(io.StringIO("1\n/cancel\n2\n"), out)
    assert plain.exchange(controller.screen()) == Action("answer", "continue")
    assert display_safe("[bold]x [/dim]") == "[bold]x [/dim]"
    assert display_safe("界 café 👩‍💻") == "界 café 👩‍💻"
    assert display_safe("\x1b]52;c;attack\x07\r\u009b2J\u202eevil") == (
        "\\u001b]52;c;attack\\u0007\\u000d\\u009b2J\\u202eevil"
    )


def test_protocol_two_and_plain_claim_focus(tmp_path):
    store = fresh(tmp_path, 1, two=False)
    item_id = store.read_jsonl(store.items_path)[0]["item_id"]
    store.write_jsonl(
        store.drafts_path,
        [
            structured_draft(
                item_id,
                claims=[
                    {"text": "First claim.", "cited": [1]},
                    {"text": "Second claim.", "cited": [2]},
                ],
            ).to_dict()
        ],
    )
    controller = LabelController(store)
    answer(controller, "n")
    answer(controller, "n")
    answer(controller, "y")
    answer(controller, "y")
    screen = controller.screen()
    assert controller.step == "A.c2.grounded"
    wire = json.loads(
        encode_frame(
            {
                "version": label_build.PROTOCOL_VERSION,
                "request_id": 1,
                "type": "screen",
                "screen": screen.payload(),
            }
        )
    )
    assert wire["version"] == 2
    assert wire["screen"]["drafts"][0]["focus"] == "Claim 2 of 2"
    output = io.StringIO()
    plain = PlainFrontend(io.StringIO("2\n"), output)
    assert plain.exchange(screen) == Action("answer", "n")
    text = output.getvalue()
    assert "Draft A\nClaim 2 of 2\nRule:" in text
    assert "▶ 2. Second claim. [2]" in text
    assert "Cited evidence\n[2] TOOL RESULT (error): 3 failed" in text
    assert "[1] REQUEST" not in text
    assert "\x1b" not in text


def many_drafts(tmp_path: Path, count: int):
    store = fresh(tmp_path, 1, two=False)
    item_id = store.read_jsonl(store.items_path)[0]["item_id"]
    store.write_jsonl(
        store.drafts_path,
        [
            structured_draft(
                item_id,
                drafter=f"PRIVATE_DRAFTER_{i}",
                claims=[
                    {"text": "First claim.", "cited": [1]},
                    {"text": "Second claim.", "cited": [2]},
                ],
            ).to_dict()
            for i in range(count)
        ],
    )
    return store


def selected_answer(controller: LabelController) -> str:
    return {
        "failed": "n",
        "worth_remembering": "n",
        "preferred": controller.drafts[-1].slot.lower(),
        "note": "continue",
        "summary": "save",
    }.get(controller.step, controller.screen().options[0].id)


@pytest.mark.parametrize("count", [3, 4])
def test_three_four_drafts_plain_navigation_and_blinded_frames(tmp_path, count):
    store = many_drafts(tmp_path, count)
    controller = LabelController(store)
    frames, rendered = [], []
    while controller.step != "summary":
        screen = controller.screen()
        frames.append(screen.payload())
        selected = selected_answer(controller)
        index = next(i for i, option in enumerate(screen.options, 1) if option.id == selected)
        output = io.StringIO()
        action = PlainFrontend(io.StringIO(f"{index}\n"), output).exchange(screen)
        assert action == Action("answer", selected)
        rendered.append(output.getvalue())
        if ".c2." in controller.step:
            assert screen.drafts[0].focus == "Claim 2 of 2"
            assert "[2] TOOL RESULT" in screen.drafts[0].cited_evidence
            assert "[1] REQUEST" not in screen.drafts[0].cited_evidence
        controller.apply(action)
    controller.apply(Action("back"))
    controller.apply(Action("back"))
    assert controller.step == "preferred"
    assert controller.screen().selected == SLOTS[count - 1].lower()
    options = {option.id: option.label for option in controller.screen().options}
    assert options["same"] == "All equally"
    assert options["neither"] == "None"
    answer(controller, selected_answer(controller))
    answer(controller, "continue")
    frames.append(controller.screen().payload())
    assert {frame["subject"] for frame in frames} >= {
        *(f"Draft {slot}" for slot in SLOTS[:count]),
        "Compare drafts",
        "Summary",
    }
    for frame in frames:
        if frame["subject"] in ("Compare drafts", "Notes", "Summary"):
            assert [draft["slot"] for draft in frame["drafts"]] == list(SLOTS[:count])
    boundary = json.dumps(frames) + "".join(rendered)
    for hidden in ("PRIVATE_DRAFTER", "draft_hash", "model_snapshot", "probabilities"):
        assert hidden not in boundary
    for slot in SLOTS[:count]:
        assert f"Draft {slot}\nClaim 2 of 2" in "".join(rendered)
    expected = controller.drafts[-1].drafter
    answer(controller, "save")
    row = store.read_jsonl(store.labels_path)[0]
    assert len(row["drafts"]) == count
    assert row["preferred"] == expected
    assert LabelController(store).done


def test_draft_slot_overflow_and_screen_validation(tmp_path, monkeypatch):
    rows = [{"drafter": f"PRIVATE_DRAFTER_{i}", "lesson": None} for i in range(5)]
    with pytest.raises(JudgeError, match="at most 4 drafts") as error:
        order_drafts("private item", rows, 1)
    assert "PRIVATE" not in str(error.value)
    assert "private item" not in str(error.value)

    store = fresh(tmp_path / "overflow", 2, two=False)
    items = store.read_jsonl(store.items_path)
    ids = [item["item_id"] for item in items]
    store.write_jsonl(
        store.drafts_path,
        [{"item_id": ids[1], "drafter": f"extra{i}", "lesson": None} for i in range(4)],
        append=True,
    )
    before = store.drafts_path.read_bytes()

    def unexpected(*args, **kwargs):
        pytest.fail("all selected items must be checked before opening a frontend")

    class UnusedTerminal(Terminal):
        def readline(self, *args, **kwargs):
            unexpected()

        def write(self, *args, **kwargs):
            unexpected()

    with monkeypatch.context() as mp:
        mp.delenv("TERM", raising=False)
        for plain in (False, True):
            with pytest.raises(JudgeError, match="at most 4 drafts"):
                label_frontend.label_session(
                    store,
                    plain=plain,
                    item_ids=tuple(ids),
                    stdin=UnusedTerminal(""),
                    stdout=UnusedTerminal(""),
                    open_go=unexpected,
                )
            assert store.drafts_path.read_bytes() == before
            assert not store.labels_path.exists()

    screen = LabelController(fresh(tmp_path / "screen", 1, two=False)).screen()
    for slots in ([""], ["AB"], ["E"], ["a"], ["A", "A"], list("ABCDE")):
        drafts = [label_controller.DisplayDraft(slot, "lesson", "evidence") for slot in slots]
        with pytest.raises(JudgeError):
            replace(screen, drafts=drafts)
    with pytest.raises(JudgeError):
        replace(screen, subject="Draft E")


@pytest.mark.parametrize("count", [3, 4])
@pytest.mark.parametrize("plain", [False, True])
def test_real_plain_entrypoint_three_four_drafts(tmp_path, count, plain):
    store = many_drafts(tmp_path, count)
    controller = LabelController(store)
    inputs = []
    while not controller.done:
        screen = controller.screen()
        selected = selected_answer(controller)
        inputs.append(str(next(i for i, o in enumerate(screen.options, 1) if o.id == selected)))
        answer(controller, selected)
    expected = store.read_jsonl(store.labels_path)[0]
    store.labels_path.unlink()
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from agent_memory.cli import main; sys.exit(main(sys.argv[1:]))",
            "--home",
            str(store.cfg.home),
            "judge",
            "label",
            "--run",
            "syn",
            *(["--plain"] if plain else []),
        ],
        input="\n".join(inputs) + "\n",
        text=True,
        capture_output=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stderr
    assert "Labeled 1" in result.stdout
    assert "\x1b" not in result.stdout
    for slot in SLOTS[:count]:
        assert f"Draft {slot}\nClaim 2 of 2" in result.stdout
    actual = store.read_jsonl(store.labels_path)[0]
    assert actual["drafts"] == expected["drafts"]
    assert actual["preferred"] == expected["preferred"]


@pytest.mark.parametrize("mode", ["--plain", "pipe", "dumb"])
def test_real_plain_entrypoint(tmp_path, mode):
    store = fresh(tmp_path, 1, two=False)
    env = {**os.environ, "TERM": "dumb" if mode == "dumb" else "xterm-256color"}
    env.pop("FORCE_COLOR", None)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from agent_memory.cli import main; sys.exit(main(sys.argv[1:]))",
            "--home",
            str(store.cfg.home),
            "judge",
            "label",
            "--run",
            "syn",
            *(["--plain"] if mode == "--plain" else []),
        ],
        input="2\n2\n1\n1\n1\n2\n1\n2\n2\n1\n",
        text=True,
        capture_output=True,
        env=env,
        timeout=20,
    )
    assert result.returncode == 0, result.stderr
    assert "Labeled 1" in result.stdout
    assert "\x1b" not in result.stdout + result.stderr
    assert store.read_jsonl(store.labels_path)[0]["drafts"]["ollama:m"]["generalizable"] == 1


@pytest.fixture(scope="module")
def real_go_binary(tmp_path_factory):
    if label_build.shutil.which("go") is None:
        pytest.skip("real label UI round trip needs Go")
    return label_build.frontend_binary(root=tmp_path_factory.mktemp("label-ui") / "cache")


@pytest.mark.parametrize("count", [3, 4])
@pytest.mark.parametrize("stage", ["claim", "comparison", "rule_supported", "store_exact"])
def test_real_go_entrypoint_three_four_drafts(tmp_path, real_go_binary, count, stage):
    """Real Python transport, Go main, and TTY input; no test-only Go protocol."""
    controller = LabelController(many_drafts(tmp_path, count))
    key = "c2.grounded" if stage == "claim" else stage
    target = "preferred" if stage == "comparison" else f"{SLOTS[count - 1]}.{key}"
    while controller.step != target:
        answer(controller, selected_answer(controller))
    screen = controller.screen()
    if stage == "comparison":
        screen = replace(screen, selected=SLOTS[count - 1].lower())
    elif stage in ("rule_supported", "store_exact"):
        screen = replace(screen, selected="u")
    path = tmp_path / "screen.json"
    path.write_text(json.dumps(screen.payload()))
    body = """
import fcntl, json, sys, termios
from pathlib import Path
from agent_memory.judge.label_controller import Action, DisplayDraft, Screen
from agent_memory.judge.label_frontend import GoFrontend
from agent_memory.judge.label_questions import Option
fcntl.ioctl(sys.stdin.fileno(), termios.TIOCSCTTY, 0)
data = json.loads(Path(sys.argv[2]).read_text())
data["drafts"] = [DisplayDraft(**d) for d in data["drafts"]]
data["options"] = [Option(**o) for o in data["options"]]
screen = Screen(**data)
frontend = GoFrontend(Path(sys.argv[1]))
try:
    assert frontend.exchange(screen) == Action("answer", screen.selected)
    frontend.finish("Finished synthetic round trip.")
finally:
    frontend.close()
print("ROUNDTRIP_OK", flush=True)
"""
    master, slave = pty.openpty()
    fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 40, 100, 0, 0))
    process = subprocess.Popen(
        [sys.executable, "-c", body, str(real_go_binary), str(path)],
        stdin=slave,
        stdout=slave,
        stderr=slave,
        start_new_session=True,
        env={**os.environ, "TERM": "xterm-256color", "NO_COLOR": "1"},
    )
    os.close(slave)
    output, submitted = bytearray(), False
    deadline = time.monotonic() + 15
    try:
        while time.monotonic() < deadline:
            if not select.select([master], [], [], 0.2)[0]:
                if process.poll() is not None:
                    break
                continue
            try:
                part = os.read(master, 65536)
            except OSError as exc:
                if exc.errno != errno.EIO:
                    raise
                break  # Linux reports the last PTY close as EIO.
            if not part:
                break
            output.extend(part)
            marker = "overgeneralization?" if stage == "rule_supported" else screen.question
            if not submitted and marker.encode() in output:
                os.write(master, b"\r")
                submitted = True
        assert submitted, output.decode(errors="replace")
        assert process.wait(timeout=3) == 0, output.decode(errors="replace")
        assert b"ROUNDTRIP_OK" in output
        assert screen.subject.encode() in output
        if stage == "claim":
            assert b"Claim 2 of 2" in output
        elif stage in ("rule_supported", "store_exact"):
            assert b"Rule:" in output
            assert b"Unclear" in output
        assert b"PRIVATE_DRAFTER" not in output
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=3)
        os.close(master)


def fake_go(tmp_path: Path):
    source = tmp_path / "source"
    source.mkdir()
    for name in ("main.go", "go.mod", "go.sum"):
        (source / name).write_text(name)
    counter = tmp_path / "builds"
    go = tmp_path / "go"
    go.write_text(
        "#!" + sys.executable + "\n"
        "import pathlib, sys, time\n"
        "if sys.argv[1] == 'version': print('go version go1.test test/arch')\n"
        "else:\n"
        f" p=pathlib.Path({str(counter)!r})\n"
        " with p.open('a') as f: f.write('build\\n')\n"
        " time.sleep(.1)\n"
        " pathlib.Path(sys.argv[sys.argv.index('-o')+1]).write_text('binary')\n"
    )
    go.chmod(0o700)
    return source, counter, go


def test_cold_cache_concurrent_launch_and_source_invalidation(tmp_path):
    source, counter, go = fake_go(tmp_path)
    root = tmp_path / "cache" / "ui"
    progress = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        paths = list(
            pool.map(
                lambda _: label_build.frontend_binary(
                    source=source, root=root, progress=progress.append, go_binary=go
                ),
                range(4),
            )
        )
    assert len(set(paths)) == 1
    assert counter.read_text() == "build\n"
    assert len(progress) == 1
    assert stat.S_IMODE(paths[0].stat().st_mode) == 0o700
    label_build.frontend_binary(source=source, root=root, go_binary=go)
    assert counter.read_text() == "build\n"
    (source / "main.go").write_text("changed")
    assert label_build.frontend_binary(source=source, root=root, go_binary=go) != paths[0]
    assert counter.read_text() == "build\nbuild\n"
    before = label_build.source_key(source, "go1")
    assert label_build.source_key(source, "go2") != before
    assert label_build.source_key(source, "go1", protocol_version=3) != before


def test_go_build_failures_symlink_refusal_and_empty_run(tmp_path, monkeypatch):
    with monkeypatch.context() as mp:
        mp.setenv("PATH", "")
        mp.delenv("TERM", raising=False)
        with pytest.raises(JudgeError, match="--plain"):
            label_build.frontend_binary()
        empty_store = synthetic_run(tmp_path / "empty", n=1)
        assert (
            label_frontend.label_session(
                empty_store, stdin=Terminal(""), stdout=Terminal("")
            ).labeled
            == 0
        )

        fallback_store = fresh(tmp_path / "fallback", 1)
        with pytest.raises(JudgeError, match="--plain"):
            label_frontend.label_session(fallback_store, stdin=Terminal(""), stdout=Terminal(""))
        assert not fallback_store.labels_path.exists()

    fail_dir = tmp_path / "fail-build"
    fail_dir.mkdir()
    source, _, _ = fake_go(fail_dir)
    failing_go = fail_dir / "failing-go"
    failing_go.write_text(
        "#!" + sys.executable + "\n"
        "import pathlib, sys\n"
        "if sys.argv[1] == 'version':\n"
        "    print('go version go1.test test/arch')\n"
        "else:\n"
        "    pathlib.Path(sys.argv[sys.argv.index('-o') + 1]).write_text('partial')\n"
        "    sys.exit(1)\n"
    )
    failing_go.chmod(0o700)
    cache_root = fail_dir / "cache" / "ui"
    with pytest.raises(JudgeError, match="--plain"):
        label_build.frontend_binary(source=source, root=cache_root, go_binary=failing_go)
    assert not list(cache_root.rglob(".build-*"))
    assert not list(cache_root.rglob("label-ui"))

    sym_dir = tmp_path / "symlink"
    sym_dir.mkdir()
    sym_source, _, sym_go = fake_go(sym_dir)
    before = {path.name: path.read_bytes() for path in sym_source.iterdir()}
    root = sym_dir / "cache" / "ui"
    root.parent.mkdir()
    target = sym_dir / "target"
    target.mkdir()
    root.symlink_to(target, target_is_directory=True)
    with pytest.raises(JudgeError, match="Unsafe"):
        label_build.frontend_binary(source=sym_source, root=root, go_binary=sym_go)
    assert {path.name: path.read_bytes() for path in sym_source.iterdir()} == before


def helper_script(tmp_path: Path, body: str) -> Path:
    binary = tmp_path / "helper"
    binary.write_text(f"#!{sys.executable}\n{body}\n")
    binary.chmod(0o700)
    return binary


@pytest.mark.parametrize("response", ["", "malformed", "stale", "duplicate"])
def test_transport_crashes_and_out_of_order_actions(tmp_path, response):
    body = (
        "import json, sys\n"
        "frame=json.loads(sys.stdin.readline())\n"
        "rid=frame['request_id']\n"
        "action={'version':2,'request_id':rid,'type':'action','action':'answer','value':'n'}\n"
    )
    if response == "malformed":
        body += "print('PRIVATE_BAD_FRAME', flush=True)\n"
    elif response == "stale":
        body += "action['request_id']=99\nprint(json.dumps(action), flush=True)\n"
    elif response == "duplicate":
        body += (
            "print(json.dumps(action), flush=True)\n"
            "print(json.dumps(action), flush=True)\n"
            "sys.stdin.readline()\n"
        )
    frontend = label_frontend.GoFrontend(helper_script(tmp_path, body))
    screen = LabelController(fresh(tmp_path / "run", 1)).screen()
    try:
        if response == "duplicate":
            assert frontend.exchange(screen) == Action("answer", "n")
        with pytest.raises(JudgeError) as error:
            frontend.exchange(screen)
        assert "PRIVATE_BAD_FRAME" not in str(error.value)
    finally:
        frontend.close()
    assert frontend.process.poll() is not None


@pytest.mark.parametrize("when", ["before_save", "after_save", "interrupt", "clash"])
def test_session_cleanup_on_disconnect_interrupt_and_clash(tmp_path, monkeypatch, capsys, when):
    store = fresh(tmp_path, 1 if when == "clash" else 2, two=False)
    closed = []

    class FailingFrontend:
        def __init__(self, _binary):
            pass

        def exchange(self, screen):
            key = screen.key.partition(":")[2]
            if when == "before_save" and screen.key.endswith(":summary"):
                raise JudgeError("Frontend disconnected before save.")
            if when == "after_save" and screen.notice == "Saved.":
                raise JudgeError("Frontend disconnected after save.")
            if when == "interrupt":
                raise KeyboardInterrupt
            if when == "clash" and key == "summary":
                # A second sitting labels the item while this one is on its last screen.
                other = LabelController(store)
                to_summary(other)
                answer(other, "save")
            value = {
                "failed": "n",
                "worth_remembering": "n",
                "note": "continue",
                "summary": "save",
            }.get(key, screen.selected)
            return Action("answer", value)

        def finish(self, message):
            raise AssertionError("should not reach completion")

        def close(self):
            closed.append(True)

    monkeypatch.delenv("TERM", raising=False)
    out = Terminal()

    def open_go(_progress):
        return FailingFrontend(tmp_path / "unused")

    if when == "interrupt":
        assert (
            label_frontend.label_session(
                store, stdin=Terminal(""), stdout=out, open_go=open_go
            ).labeled
            == 0
        )
        assert "Stopped" in out.getvalue()
    elif when == "clash":
        with pytest.raises(JudgeError, match="Another sitting has saved"):
            label_frontend.label_session(store, stdin=Terminal(""), stdout=out, open_go=open_go)
        assert "Saved" not in out.getvalue()
        [label] = store.labels().values()
        assert "relabeled_at" not in label
    else:
        with pytest.raises(JudgeError, match="disconnected"):
            label_frontend.label_session(store, stdin=Terminal(""), stdout=out, open_go=open_go)
        assert "Saved" not in out.getvalue()
    assert closed == [True]
    assert len(store.read_jsonl(store.labels_path)) == (1 if when in ("after_save", "clash") else 0)


class Steps:
    """A controller that is neither labeling's nor admission review's: some screens, then done."""

    def __init__(self, steps: int) -> None:
        self.left = steps
        self.applied: list[Action] = []
        self.stopped = False

    @property
    def done(self) -> bool:
        return self.stopped or not self.left

    def screen(self) -> Screen:
        return Screen(1, 1, "Turn", f"step:{self.left}", "", "", "", "Go on?", [])

    def apply(self, action: Action) -> None:
        self.applied.append(action)
        self.left -= 1

    def result_text(self) -> str:
        return f"Applied {len(self.applied)}."


def test_drive_loop_go_plain_interrupt_and_done_controller(monkeypatch):
    def say(text: str) -> None:
        pytest.fail("the helper is not built here, so there is no progress to report")

    def run_go(interrupted: bool) -> None:
        calls: list[tuple[object, ...]] = []

        class Frontend:
            def __init__(self, binary):
                calls.append(("open", binary))

            def exchange(self, screen):
                if interrupted and screen.key == "step:1":
                    raise KeyboardInterrupt
                calls.append(("screen", screen.key))
                return Action("answer", "y")

            def finish(self, message):
                calls.append(("finish", message))

            def close(self):
                calls.append(("close",))

        def open_frontend(progress):
            calls.append(("build", {"progress": progress}))
            return Frontend(Path("/helper"))

        with monkeypatch.context() as mp:
            mp.delenv("TERM", raising=False)
            controller = Steps(2)
            label_frontend.drive(
                controller,
                progress=say,
                stdin=Terminal(""),
                stdout=Terminal(""),
                open_go=open_frontend,
            )
        # The helper's build reports its progress to whoever asked for the sitting.
        assert calls.pop(0) == ("build", {"progress": say})
        if interrupted:
            # What was applied stays applied, and the helper is closed without a last message.
            assert calls == [("open", Path("/helper")), ("screen", "step:2"), ("close",)]
            assert (controller.applied, controller.stopped) == ([Action("answer", "y")], True)
        else:
            assert calls == [
                ("open", Path("/helper")),
                ("screen", "step:2"),
                ("screen", "step:1"),
                ("finish", "Applied 2."),
                ("close",),
            ]
            assert (controller.applied, controller.stopped) == ([Action("answer", "y")] * 2, False)

    for interrupted in (False, True):
        run_go(interrupted)

    def unexpected(*args, **kwargs):
        pytest.fail("a controller with nothing to ask needs neither a terminal nor the helper")

    class ExplodingStream(io.StringIO):
        def isatty(self) -> bool:
            unexpected()

        def readline(self, *args, **kwargs) -> str:
            unexpected()

        def write(self, *args, **kwargs) -> int:
            unexpected()

    for plain in (False, True):
        controller = Steps(0)
        label_frontend.drive(
            controller,
            plain=plain,
            stdin=ExplodingStream(),
            stdout=ExplodingStream(),
            open_go=unexpected,
        )
        assert not controller.stopped

    for plain in (True, False):
        with monkeypatch.context() as mp:
            mp.delenv("TERM", raising=False)
            # plain=True forces PlainFrontend even on a TTY; plain=False falls back when not a TTY.
            source = Terminal("skip\n") if plain else io.StringIO("skip\n")
            output = Terminal() if plain else io.StringIO()
            controller = Steps(2)
            label_frontend.drive(
                controller,
                plain=plain,
                stdin=source,
                stdout=output,
                open_go=lambda _p: pytest.fail("no Go"),
            )
        # One answer, then the input ends: that reads as quit, which the controller is handed.
        assert controller.applied == [Action("skip"), Action("quit")]
        assert "Go on?" in output.getvalue()


def test_controller_unknown_item_id_review_all_limit_and_summary_redo(tmp_path):
    store = fresh(tmp_path, 4, two=False)
    with pytest.raises(JudgeError, match="no such item in this run"):
        LabelController(store, item_ids=["00000000-0000-0000-0000-000000009999"])

    capped = LabelController(store, limit=2)
    assert len(capped.todo) == 2

    # Redo via the summary screen's "redo" option resets answers for re-entry.
    to_summary(capped)
    assert capped.step == "summary"
    answer(capped, "redo")
    assert capped.step == "failed"
    assert capped.notice == "Review each answer, then save."
    to_summary(capped)
    answer(capped, "save")
    to_summary(capped)
    answer(capped, "save")
    assert capped.done
    assert capped.labeled == 2

    # Review mode without explicit item_ids shuffles all labeled items and opens on review.
    review = LabelController(store, review=True, seed=3)
    assert len(review.todo) == 2
    assert review.step == "review"
    assert review.screen().subject == "Review"
    answer(review, "keep")
    answer(review, "keep")
    assert review.done
    assert review.labeled == 0


def test_go_frontend_lifecycle_errors_and_plain_eof_or_invalid_note(tmp_path):
    with pytest.raises(JudgeError, match="Could not launch label UI"):
        label_frontend.GoFrontend(tmp_path / "does-not-exist-helper")

    eof_dir = tmp_path / "ignore-eof"
    eof_dir.mkdir()
    ignoring_binary = helper_script(eof_dir, "import time\nwhile True: time.sleep(1)")
    ignoring_frontend = label_frontend.GoFrontend(ignoring_binary)
    ignoring_frontend.close()
    assert ignoring_frontend.process.poll() is not None

    bad_dir = tmp_path / "bad-finish"
    bad_dir.mkdir()
    exit_bad = helper_script(
        bad_dir,
        "import json, sys\n"
        "frame = json.loads(sys.stdin.readline())\n"
        "if frame['type'] == 'done':\n"
        "    sys.exit(2)\n",
    )
    frontend = label_frontend.GoFrontend(exit_bad)
    try:
        with pytest.raises(JudgeError, match="failed while closing"):
            frontend.finish("Done.")
    finally:
        frontend.close()
    assert frontend.process.poll() == 2

    # PlainFrontend: invalid note rejected with guidance, then EOF inside note quits cleanly.
    controller = LabelController(fresh(tmp_path / "plain", 1, two=False))
    to_summary(controller)
    summary_screen = controller.screen()
    assert PlainFrontend(io.StringIO("r\n"), io.StringIO()).exchange(summary_screen) == Action(
        "redo"
    )
    assert PlainFrontend(io.StringIO("b\n"), io.StringIO()).exchange(summary_screen) == Action(
        "back"
    )
    assert PlainFrontend(io.StringIO("s\n"), io.StringIO()).exchange(summary_screen) == Action(
        "skip"
    )
    assert PlainFrontend(io.StringIO(""), io.StringIO()).exchange(summary_screen) == Action("quit")

    controller.apply(Action("back"))
    note_screen = controller.screen()
    out = io.StringIO()
    action = PlainFrontend(io.StringIO("1\nbad\x1bnote\n1\n"), out).exchange(note_screen)
    assert "Use one line of plain text, at most 4096 bytes." in out.getvalue()
    assert action == Action("quit")
