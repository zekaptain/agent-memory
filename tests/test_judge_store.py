"""Crash recovery for run files, including human labels and verdict rewrites."""

import json
import os
import re
import stat
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import pytest

from agent_memory import endpoints
from agent_memory.judge import pipeline
from agent_memory.judge.report import build_report
from agent_memory.judge.store import JudgeError, RunStore, sole_writer
from tests.test_judge import lesson_reply, synthetic_run


def test_store_reads_recover_torn_lines_and_report_corruption_without_content(tmp_path):
    torn_path = tmp_path / "torn.jsonl"
    for tail in (b'{"private":', b'{"private":"\xe2\x82'):
        torn_path.write_bytes(b'{"item_id":"finished"}\n' + tail)
        assert RunStore.read_jsonl(torn_path) == [{"item_id": "finished"}]

    corrupt_path = tmp_path / "corrupt.jsonl"
    for suffix in (b"\n", b'\n{"item_id":"later"}\n'):
        corrupt_path.write_bytes(b'{"item_id":"finished"}\nprivate-invalid-json' + suffix)
        with pytest.raises(JudgeError) as error:
            RunStore.read_jsonl(corrupt_path)
        assert str(corrupt_path) in str(error.value)
        assert "line 2" in str(error.value)
        assert "private-invalid-json" not in str(error.value)

    strict_path = tmp_path / "examples.jsonl"
    strict_path.write_bytes(b'{"id":"whole"}\n{"id":"also whole"}')
    assert len(RunStore.read_jsonl(strict_path, strict=True)) == 2
    strict_path.write_bytes(b'{"id":"whole"}\n{"id":"PRIVATE_CONT')
    assert RunStore.read_jsonl(strict_path) == [{"id": "whole"}]
    with pytest.raises(JudgeError, match="line 2") as error:
        RunStore.read_jsonl(strict_path, strict=True)
    assert "PRIVATE_CONT" not in str(error.value)

    damaged_store = synthetic_run(tmp_path / "damaged-run", n=1)
    damaged_store.run_json.write_text('{"PRIVATE_CONTENT":')
    with pytest.raises(JudgeError) as error:
        damaged_store.read_run()
    assert str(damaged_store.run_json) in str(error.value)
    assert "PRIVATE_CONTENT" not in str(error.value)

    nameless_store = synthetic_run(tmp_path / "nameless-label", n=1)
    nameless_store.write_jsonl(
        nameless_store.labels_path, [{"failed": True, "note": "PRIVATE_CONTENT"}]
    )
    with pytest.raises(JudgeError, match="names no item") as error:
        nameless_store.labels()
    assert "PRIVATE_CONTENT" not in str(error.value)


@pytest.mark.parametrize("finished", [b"", b'{"item_id":"finished"}\n'], ids=["alone", "after"])
@pytest.mark.parametrize(
    "tail",
    [b'{"private":', b'{"private":"\xe2\x82', b'{"private":"' + b"x" * 200_000],
    ids=["cut", "cut inside a character", "longer than a block"],
)
def test_append_drops_a_torn_final_line_instead_of_joining_it(tmp_path, finished, tail):
    path = tmp_path / "verdicts.jsonl"
    path.write_bytes(finished + tail)
    before = RunStore.read_jsonl(path)
    assert RunStore.write_jsonl(path, [{"item_id": "next"}], append=True) == 1
    assert RunStore.read_jsonl(path) == [*before, {"item_id": "next"}]
    assert b"private" not in path.read_bytes()


def test_store_writes_are_durable_atomic_and_private(tmp_path, monkeypatch):
    verdicts = tmp_path / "verdicts.jsonl"
    verdicts.write_bytes(b'{"item_id":"finished"}\n{"item_id":"whole"}')
    RunStore.write_jsonl(verdicts, [{"item_id": "next"}], append=True)
    assert [row["item_id"] for row in RunStore.read_jsonl(verdicts)] == [
        "finished",
        "whole",
        "next",
    ]

    labels = tmp_path / "labels.jsonl"
    assert RunStore.write_jsonl(labels, [{"n": 1}, {"n": 2}]) == 2
    assert RunStore.write_jsonl(labels, [{"n": 3}]) == 1
    assert RunStore.write_jsonl(labels, [{"n": 4}], append=True) == 1
    assert RunStore.read_jsonl(labels) == [{"n": 3}, {"n": 4}]
    assert stat.S_IMODE(labels.stat().st_mode) == 0o600

    private_store = synthetic_run(tmp_path / "private", n=1)
    private_store.update_run(note="changed")
    build_report(private_store)
    RunStore.write_jsonl(private_store.root / "appended.jsonl", [{"n": 1}], append=True)
    for path in [private_store.root, *private_store.root.rglob("*")]:
        assert stat.S_IMODE(path.stat().st_mode) == (0o700 if path.is_dir() else 0o600), path

    durable_dir = tmp_path / "durable"
    durable_dir.mkdir()
    order: list[str] = []
    fsync, replace = os.fsync, os.replace
    with monkeypatch.context() as mp:
        mp.setattr(os, "fsync", lambda fd: (order.append("fsync"), fsync(fd))[1])
        mp.setattr(os, "replace", lambda a, b: (order.append("replace"), replace(a, b))[1])
        RunStore.write_jsonl(durable_dir / "labels.jsonl", [{"item_id": "a"}])
    assert order == ["fsync", "replace"]
    assert [path.name for path in durable_dir.iterdir()] == ["labels.jsonl"]


def test_decide_resumes_after_a_verdict_row_was_cut_off(tmp_path):
    store = synthetic_run(tmp_path, n=3)
    path = store.verdicts_path("rules")
    before = [row["item_id"] for row in store.read_jsonl(path)]
    data = path.read_bytes()
    path.write_bytes(data[:-40])  # The run was killed while it appended its last row.
    assert [row["item_id"] for row in store.read_jsonl(path)] == before[:-1]

    summary = pipeline.decide_items(
        store.cfg, store.run_id, ["rules"], store=store, record_events=False
    )

    assert summary.written == {"rules": 1}
    assert [row["item_id"] for row in store.read_jsonl(path)] == before


def test_sole_writer_refuses_concurrent_decide_and_draft(tmp_path, monkeypatch):
    """sole_writer guards a single file and refuses concurrent decide_items and draft_items."""
    primitive = tmp_path / "primitive"
    drafts, verdicts = primitive / "drafts.jsonl", primitive / "verdicts" / "rules.jsonl"
    with sole_writer(drafts):
        with sole_writer(verdicts):  # Another file, so another command may write it.
            pass
        with (
            pytest.raises(JudgeError, match="another command is writing") as error,
            sole_writer(drafts),
        ):
            pass
        assert str(drafts) in str(error.value)
    with sole_writer(drafts):
        pass
    assert not drafts.exists()  # Holding a file does not create it.

    decide_store = synthetic_run(tmp_path / "decide", n=3)
    path = decide_store.verdicts_path("llm:m")
    started, release = threading.Event(), threading.Event()
    held_once = threading.Event()
    defaults = {
        "failed": "no",
        "incomplete": "no",
        "category": "none",
        "generalizable": "1",
        "enforced": "none",
    }

    def post_decide(url, body, **kwargs):
        if not held_once.is_set():
            held_once.set()
            started.set()
            assert release.wait(30)
        prompt = body["messages"][-1]["content"]
        data = {
            qid: {"answer": defaults.get(qid, "yes"), "probability": 0.9}
            for qid in re.findall(r'- id "([^"]+)"', prompt)
        }
        return {"model": "m", "message": {"content": json.dumps(data)}}, 10.0

    with monkeypatch.context() as mp:
        mp.setattr(endpoints, "post_json", post_decide)
        decide = partial(
            pipeline.decide_items,
            decide_store.cfg,
            decide_store.run_id,
            ["llm:m"],
            store=decide_store,
            record_events=False,
        )
        with ThreadPoolExecutor(1) as pool:
            first = pool.submit(decide)
            assert started.wait(30)
            try:
                with pytest.raises(JudgeError, match="another command is writing"):
                    decide()
            finally:
                release.set()
            assert first.result(30).written == {"llm:m": 3}
    judged = [row["item_id"] for row in decide_store.read_jsonl(path)]
    assert judged == [item["item_id"] for item in decide_store.read_jsonl(decide_store.items_path)]

    draft_store = synthetic_run(tmp_path / "draft", n=2)
    draft_store.drafts_path.unlink()
    draft_started, draft_release = threading.Event(), threading.Event()
    draft_held = threading.Event()

    def post_draft(url, body, **kwargs):
        if body["model"] == "first" and not draft_held.is_set():
            draft_held.set()
            draft_started.set()
            assert draft_release.wait(30)
        reply = json.dumps(lesson_reply("Run tests first.", cited=(1,)))
        return {"model": body["model"], "message": {"content": reply}}, 12.0

    with monkeypatch.context() as mp:
        mp.setattr(endpoints, "post_json", post_draft)
        draft = partial(
            pipeline.draft_items, draft_store.cfg, draft_store.run_id, store=draft_store
        )
        with ThreadPoolExecutor(1) as pool:
            first_draft = pool.submit(draft, "ollama:first")
            assert draft_started.wait(30)
            try:
                # Another drafter writes the same file, so it is refused as well.
                with pytest.raises(JudgeError, match="another command is writing"):
                    draft("ollama:second")
            finally:
                draft_release.set()
            assert first_draft.result(30).written == 2
    rows = draft_store.read_jsonl(draft_store.drafts_path)
    assert [row["drafter"] for row in rows] == ["ollama:first"] * 2
    assert all(row["rule"] == "Run tests first." and len(row["claims"]) == 1 for row in rows)


def test_concurrent_run_updates_and_label_save_safety(tmp_path, monkeypatch):
    run_store = synthetic_run(tmp_path / "run-updates", n=1)
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda i: run_store.update_run(**{f"field_{i}": i}), range(40)))
    run = run_store.read_run()
    assert [run.get(f"field_{i}") for i in range(40)] == list(range(40))

    label_store = synthetic_run(tmp_path / "label-saves", n=1)
    label_store.labels_path.unlink()
    ids = [f"item-{i}" for i in range(40)]
    with ThreadPoolExecutor(8) as pool:
        list(
            pool.map(
                lambda i: label_store.save_label({"item_id": i, "failed": False}, seen=None), ids
            )
        )
    assert sorted(label_store.labels()) == sorted(ids)
    assert len(label_store.read_jsonl(label_store.labels_path)) == 40

    seen_store = synthetic_run(tmp_path / "seen-check", n=2)
    first, second = seen_store.labels().values()
    saved = seen_store.save_label({**first, "note": "mine"}, seen=first)
    assert list(saved) == [first["item_id"], second["item_id"]]  # A relabel keeps its place.
    assert saved[first["item_id"]]["note"] == "mine"
    before = seen_store.labels_path.read_bytes()
    for stale in (first, None):
        with pytest.raises(JudgeError, match="Another sitting has saved"):
            seen_store.save_label({**first, "note": "theirs"}, seen=stale)
    with pytest.raises(JudgeError, match="Another sitting has saved"):
        seen_store.save_label({"item_id": "new", "failed": True}, seen=first)
    assert seen_store.labels_path.read_bytes() == before
    # What comes back is what a later reader sees, so it serves as the next `seen`.
    again = seen_store.save_label({**first, "note": "mine again"}, seen=saved[first["item_id"]])
    assert again == seen_store.labels()

    failed_store = synthetic_run(tmp_path / "failed-save", n=1)
    failed_before = failed_store.labels_path.read_bytes()
    (label,) = failed_store.labels().values()
    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", lambda *args: (_ for _ in ()).throw(OSError("disk full")))
        with pytest.raises(OSError, match="disk full"):
            failed_store.save_label({**label, "note": "changed"}, seen=label)
    assert failed_store.labels_path.read_bytes() == failed_before
    assert not list(failed_store.root.glob(".labels*"))
    assert failed_store.save_label({**label, "note": "changed"}, seen=label)  # The lock was let go.


def test_verdict_files_and_live_days_are_listed_in_name_order(tmp_path):
    store = synthetic_run(tmp_path, n=2)
    assert list(store.verdicts_by_file()) == ["llm_ref", "rules"]
    assert store.verdicts_by_file()["llm_ref"] == store.verdicts("llm:ref")
    assert len(store.verdicts("rules")) == 2
    # A file is read whatever it is called, as the copy a person leaves beside one always was.
    copy = store.verdicts_dir / "rules copy.jsonl"
    copy.write_bytes(store.verdicts_path("rules").read_bytes())
    assert list(store.verdicts_by_file()) == ["llm_ref", "rules copy", "rules"]
    assert store.verdicts_by_file()["rules copy"] == store.verdicts("rules")
    copy.unlink()
    assert store.live_days() == []
    for day in ("2026-11-02", "2026-11-01"):
        store.live_day(day).create({"live_day": day})
    (store.live_dir / "stray.txt").write_text("not a day")
    assert [day.root.name for day in store.live_days()] == ["2026-11-01", "2026-11-02"]
    assert RunStore(store.cfg, "none-yet").verdicts_by_file() == {}
