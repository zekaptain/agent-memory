"""Synthetic admission fitting, provenance, isolation and privacy regressions."""

from __future__ import annotations

import copy
import json
import math
from typing import Any

import pytest

from agent_memory import endpoints
from agent_memory.admission import AdmissionError, approver
from agent_memory.admission.cli import _locked
from agent_memory.admission.embed import DEFAULT_EMBEDDER, make_embedder
from agent_memory.admission.examples import example_for, import_labels
from agent_memory.admission.fit import fit_approver
from agent_memory.admission.store import AdmissionStore, memory_split, write_jsonl
from agent_memory.config import Config
from agent_memory.endpoints import EgressError
from agent_memory.judge.backends.base import answer_from_probabilities
from agent_memory.judge.drafter import draft_hash
from agent_memory.judge.questions import BY_ID, DEFAULT_THRESHOLDS
from agent_memory.judge.store import JudgeError
from tests.test_judge import structured_draft, synthetic_run

BACKEND = "llm:ref"


def _mock_embed(monkeypatch):
    calls = []

    def post(url, body, **kwargs):
        calls.append((url, body))
        return {"embeddings": [[1.0, 0.0, 0.0]]}, 1.0

    monkeypatch.setattr(endpoints, "post_json", post)
    return calls


def _freeze(store):
    store.update_run(
        frozen={
            "frozen_at": "2026-01-01T00:00:00+00:00",
            "backends": {BACKEND: {"thresholds": dict(DEFAULT_THRESHOLDS)}},
        }
    )


def _row(
    i: int, label: bool, split="calibration", *, item_id=None, unanswered=()
) -> dict[str, Any]:
    p = 0.95 if label else 0.1
    answers: dict[str, Any] = {
        gate: {"probabilities": {"yes": p, "no": 1 - p}}
        for gate in ("grounded", "faithful", "rule_supported")
    }
    answers["generalizable"] = {"probabilities": {"0": 0.05, "1": 0.9, "2": 0.05}}
    answers["enforced"] = {"probabilities": {"none": 0.95, "tooling": 0.05}}
    for gate in unanswered:
        # As a backend records a question its judge did not answer: a uniform placeholder.
        answers[gate] = answer_from_probabilities(
            BY_ID[gate], {}, method="llm_json_missing"
        ).to_dict()
    iid = item_id or f"item-{i}"
    return example_for(
        {
            "rule": f"Lesson {i}.",
            "kind": "project_fact" if label else "process",
            "claims": [{"text": "A synthetic claim.", "cited": [1]}],
        },
        {"item_id": iid, "caller": "human"},
        {
            "run_id": "synthetic",
            "backend": BACKEND,
            "answers": answers,
            "thresholds": DEFAULT_THRESHOLDS,
            "projection_hash": f"projection-{i}",
            "draft_hash": f"draft-{i}",
        },
        [1.0, 0.0, 0.0] if label else [0.0, 1.0, 0.0],
        source=f"exp/synthetic/{iid}/drafter-{i}",
        label=label,
        split=split,
    )


def _fit(tmp_path, rows=None):
    cfg = Config(home=tmp_path / "production")
    store = AdmissionStore(cfg)
    rows = (
        rows
        if rows is not None
        else [_row(i, bool(i % 2), "calibration" if i < 30 else "held_out") for i in range(80)]
    )
    write_jsonl(store.examples_path, rows)
    model = fit_approver(cfg, backend=BACKEND, embedder=DEFAULT_EMBEDDER)
    return cfg, store, model, rows


def test_import_v4_exact_labels_reimport_corrections_and_backend_isolation(tmp_path, monkeypatch):
    # Frozen v4 requirement, exact-draft label import, and embedding reuse.
    with monkeypatch.context() as mp:
        v4_dir = tmp_path / "v4"
        v4_dir.mkdir()
        source = synthetic_run(v4_dir)
        cfg = Config(home=v4_dir / "production")
        calls = _mock_embed(mp)
        with pytest.raises(AdmissionError, match="frozen"):
            import_labels(cfg, source.root, backend=BACKEND, embedder=DEFAULT_EMBEDDER)
        assert calls == []
        _freeze(source)
        assert import_labels(cfg, source.root, backend=BACKEND, embedder=DEFAULT_EMBEDDER) == 20
        store = AdmissionStore(cfg)
        rows = store.read_examples()
        assert len(rows) == 20
        assert sum(row["label"] for row in rows) == 3
        assert all(type(row["label"]) is bool for row in rows)
        assert all(set(row["gates"]) == {BACKEND} for row in rows)
        assert all(row["human_labels"]["rule_supported"] == row["rule_supported"] for row in rows)
        assert all(row["judge_thresholds"][BACKEND]["rule_supported"] == 0.5 for row in rows)
        assert {row["split"] for row in rows} == {"calibration", "held_out"}
        assert "SENTINEL_STATE_TEXT" not in store.examples_path.read_text()
        assert all("SENTINEL_STATE_TEXT" not in str(body) for _, body in calls)
        assert all(url.endswith("/api/embed") for url, _ in calls)
        assert import_labels(cfg, source.run_json, backend=BACKEND, embedder=DEFAULT_EMBEDDER) == 0
        assert len(calls) == 20  # Unchanged lessons reuse embeddings, including label corrections.
        source.update_run(questions_version="questions_v3")
        with pytest.raises(AdmissionError, match="questions_v4"):
            import_labels(cfg, source.root, backend=BACKEND, embedder=DEFAULT_EMBEDDER)

    # Reimport label corrections, obsolete example removal, and auto-mode disarming.
    with monkeypatch.context() as mp:
        reimport_dir = tmp_path / "reimport"
        reimport_dir.mkdir()
        source = synthetic_run(reimport_dir, n=1)
        _freeze(source)
        calls = _mock_embed(mp)
        cfg = Config(home=reimport_dir / "production")
        import_labels(cfg, source.root, backend=BACKEND, embedder=DEFAULT_EMBEDDER)
        store = AdmissionStore(cfg)
        labels = source.read_jsonl(source.labels_path)
        labels[0]["drafts"]["ollama:m"]["store_exact"] = True
        source.write_jsonl(source.labels_path, labels)
        assert import_labels(cfg, source.root, backend=BACKEND, embedder=DEFAULT_EMBEDDER) == 1
        assert store.read_examples()[0]["label"] is True
        assert len(calls) == 1
        store.write_state(mode="auto", approver_version="old")
        labels[0]["drafts"]["ollama:m"]["store_exact"] = None
        source.write_jsonl(source.labels_path, labels)
        with pytest.raises(AdmissionError, match="no matching"):
            import_labels(cfg, source.root, backend=BACKEND, embedder=DEFAULT_EMBEDDER)
        assert store.read_examples() == []
        assert store.read_state()["mode"] == "shadow"

    # Per-backend import arms do not overwrite another backend's features.
    with monkeypatch.context() as mp:
        arms_dir = tmp_path / "arms"
        arms_dir.mkdir()
        source = synthetic_run(arms_dir, n=1)
        _freeze(source)
        source.update_run(
            frozen={
                "backends": {
                    BACKEND: {"thresholds": DEFAULT_THRESHOLDS},
                    "rules": {"thresholds": DEFAULT_THRESHOLDS},
                }
            }
        )
        _mock_embed(mp)
        cfg = Config(home=arms_dir / "production")
        import_labels(cfg, source.root, backend=BACKEND, embedder=DEFAULT_EMBEDDER)
        import_labels(cfg, source.root, backend="rules", embedder=DEFAULT_EMBEDDER)
        rows = AdmissionStore(cfg).read_examples()
        assert len(rows) == 2
        assert len(approver.select_examples(rows, BACKEND, DEFAULT_EMBEDDER)) == 1
        assert len(approver.select_examples(rows, "rules", DEFAULT_EMBEDDER)) == 1


def test_import_source_validation_and_label_filtering(tmp_path, monkeypatch):
    # Skip stale, unclear, declined, and non-boolean labels without embedding or writing examples.
    for idx, (target, field, value) in enumerate(
        (
            ("label", "draft_hash", "stale"),
            ("label", "store_exact", None),
            ("label", "store_exact", 1),
            ("verdict", "draft_hash", "stale"),
            ("verdict", "projection_hash", "stale"),
            ("verdict", "questions_version", "questions_v3"),
            ("draft", "declined", True),
        )
    ):
        with monkeypatch.context() as mp:
            case_dir = tmp_path / f"skip-{idx}"
            case_dir.mkdir()
            source = synthetic_run(case_dir, n=1)
            _freeze(source)
            calls = _mock_embed(mp)
            if target == "label":
                rows = source.read_jsonl(source.labels_path)
                rows[0]["worth_remembering"] = True
                rows[0]["drafts"]["ollama:m"][field] = value
                source.write_jsonl(source.labels_path, rows)
            else:
                path = source.drafts_path if target == "draft" else source.verdicts_path(BACKEND)
                rows = source.read_jsonl(path)
                rows[0][field] = value
                source.write_jsonl(path, rows)
            cfg = Config(home=case_dir / "production")
            with pytest.raises(AdmissionError, match="no matching"):
                import_labels(cfg, source.root, backend=BACKEND, embedder=DEFAULT_EMBEDDER)
            assert calls == []
            assert not (cfg.home / "admission" / "examples.jsonl").exists()

    # A cut-off trailing verdict line is tolerated just as the judge reads it.
    with monkeypatch.context() as mp:
        trunc_dir = tmp_path / "truncated"
        trunc_dir.mkdir()
        source = synthetic_run(trunc_dir, n=4)
        _freeze(source)
        with source.verdicts_path(BACKEND).open("ab") as stream:
            stream.write(b'{"item_id": "cut off he')
        _mock_embed(mp)
        cfg = Config(home=trunc_dir / "production")
        assert import_labels(cfg, source.root, backend=BACKEND, embedder=DEFAULT_EMBEDDER) == 4

    # A damaged row in the middle of a source file is refused and named.
    with monkeypatch.context() as mp:
        damaged_dir = tmp_path / "damaged"
        damaged_dir.mkdir()
        source = synthetic_run(damaged_dir, n=2)
        _freeze(source)
        path = source.verdicts_path(BACKEND)
        path.write_bytes(b"{not json}\n" + path.read_bytes())
        calls = _mock_embed(mp)
        cfg = Config(home=damaged_dir / "production")
        with pytest.raises(AdmissionError, match=r"llm_ref\.jsonl"):
            import_labels(cfg, source.root, backend=BACKEND, embedder=DEFAULT_EMBEDDER)
        assert calls == []
        assert not (cfg.home / "admission" / "examples.jsonl").exists()

    # Missing, non-object, or malformed run.json is refused before import.
    for idx, body in enumerate((None, "[]", "{not json")):
        case_dir = tmp_path / f"bad-run-{idx}"
        source = case_dir / "not-a-run"
        source.mkdir(parents=True)
        if body is not None:
            (source / "run.json").write_text(body)
        cfg = Config(home=case_dir / "production")
        with pytest.raises(AdmissionError, match=r"valid judge run\.json"):
            import_labels(cfg, source, backend=BACKEND, embedder=DEFAULT_EMBEDDER)


def test_import_structured_fields_model_identity_and_redaction(tmp_path, monkeypatch):
    # Structured claims, frozen backend check, and silent draft-mutation refusal.
    with monkeypatch.context() as mp:
        struct_dir = tmp_path / "structured"
        struct_dir.mkdir()
        source = synthetic_run(struct_dir, n=1)
        _freeze(source)
        calls = _mock_embed(mp)
        draft = structured_draft(source.read_jsonl(source.items_path)[0]["item_id"]).to_dict()
        source.write_jsonl(source.drafts_path, [draft])
        labels = source.read_jsonl(source.labels_path)
        labels[0]["drafts"]["ollama:m"]["draft_hash"] = draft_hash(draft["lesson"])
        source.write_jsonl(source.labels_path, labels)
        verdicts = source.read_jsonl(source.verdicts_path(BACKEND))
        verdicts[0]["draft_hash"] = draft_hash(draft["lesson"])
        source.write_jsonl(source.verdicts_path(BACKEND), verdicts)
        cfg = Config(home=struct_dir / "production")
        with pytest.raises(AdmissionError, match="no frozen thresholds"):
            import_labels(cfg, source.root, backend="other", embedder=DEFAULT_EMBEDDER)
        assert import_labels(cfg, source.root, backend=BACKEND, embedder=DEFAULT_EMBEDDER) == 1
        example = AdmissionStore(cfg).read_examples()[0]
        assert example["rule"] == draft["rule"]
        assert example["kind"] == draft["kind"]
        assert example["claims"] == [claim["text"] for claim in draft["claims"]]
        assert all(claim["text"] in calls[0][1]["input"] for claim in draft["claims"])
        draft["rule"] = "A silently changed rule."
        source.write_jsonl(source.drafts_path, [draft])
        with pytest.raises(AdmissionError, match="no longer match"):
            import_labels(cfg, source.root, backend=BACKEND, embedder=DEFAULT_EMBEDDER)

    # Secrets from token_path are redacted before embedding and persistence.
    with monkeypatch.context() as mp:
        redact_dir = tmp_path / "redaction"
        redact_dir.mkdir()
        source = synthetic_run(redact_dir, n=1)
        _freeze(source)
        cfg = Config(home=redact_dir / "production")
        cfg.home.mkdir(mode=0o700)
        secret = "private-ledger-bearer-value"
        cfg.token_path.write_text(secret)
        cfg.token_path.chmod(0o600)
        drafts = source.read_jsonl(source.drafts_path)
        drafts[0]["lesson"] = f"Never disclose {secret}."
        source.write_jsonl(source.drafts_path, drafts)
        labels = source.read_jsonl(source.labels_path)
        labels[0]["drafts"]["ollama:m"]["draft_hash"] = draft_hash(drafts[0]["lesson"])
        source.write_jsonl(source.labels_path, labels)
        verdicts = source.read_jsonl(source.verdicts_path(BACKEND))
        verdicts[0]["draft_hash"] = draft_hash(drafts[0]["lesson"])
        source.write_jsonl(source.verdicts_path(BACKEND), verdicts)
        calls = _mock_embed(mp)
        import_labels(cfg, source.root, backend=BACKEND, embedder=DEFAULT_EMBEDDER)
        assert secret not in json.dumps(calls)
        assert secret not in AdmissionStore(cfg).examples_path.read_text()


def test_fit_determinism_calibration_cuts_heldout_isolation_and_auto_bar(tmp_path):
    cfg, store, model, rows = _fit(tmp_path / "main")
    assert fit_approver(cfg, backend=BACKEND, embedder=DEFAULT_EMBEDDER) == model
    assert model["counts"] == {"calibration": 30, "held_out": 50, "positive_calibration": 15}
    assert model["optimizer"]["steps"] == 1200
    assert len(model["weights"]) == len(model["features"]) == len(model["means"])
    assert model["metrics"]["held_out"]["precision"] == 1
    assert model["metrics"]["held_out"]["scored_writes"] == 25
    assert approver.can_auto(model)
    assert not approver.can_auto(model, min_writes=26)
    serialized = store.approver_path.read_text()
    assert "A synthetic claim." not in serialized
    assert "Lesson 1." not in serialized

    # Calibration cuts meet precision and miss budgets; held-out metrics include all expected keys.
    stored_rows = store.read_examples()
    calibration = [row for row in stored_rows if row["split"] == "calibration"]
    results = [approver.score(model, row, stored_rows) for row in calibration]
    assert model["metrics"]["calibration"]["precision"] >= 0.85
    assert model["metrics"]["calibration"]["miss"] <= model["frozen_judge_miss"]
    assert model["p_lo"] <= model["p_hi"]
    for cut in sorted({0.0, *(result["score"] for result in results)}):
        eligible = [
            row["label"]
            for row, result in zip(calibration, results, strict=True)
            if row["judge_action"] != "discard"
            and result["max_similarity"] >= model["similarity_floor"]
            and result["score"] >= cut
        ]
        if cut < model["p_hi"]:
            assert not eligible or sum(eligible) / len(eligible) < 0.85
    assert set(model["metrics"]["held_out"]) >= {"precision", "miss", "coverage", "brier", "auroc"}

    # Precision and scored-write count boundaries for auto eligibility.
    for precision, writes, allowed in (
        (0.8, 20, True),
        (0.799999, 20, False),
        (1.0, 19, False),
        (None, 0, False),
    ):
        probe = copy.deepcopy(model)
        probe["metrics"]["held_out"].update(precision=precision, scored_writes=writes)
        assert approver.can_auto(approver.seal(probe)) is allowed

    # Mutating held-out rows never alters fitted weights, features, or calibration cuts.
    for row in rows[30:]:
        row["label"] = not row["label"]
        row["kind"] = "held-out-only-kind"
        row["caller"] = "held-out-only-caller"
        row["embedding"] = [0, 0, 1]
        row["gates"][BACKEND] = {}
    write_jsonl(store.examples_path, rows)
    changed = fit_approver(cfg, backend=BACKEND, embedder=DEFAULT_EMBEDDER)
    for key in (
        "weights",
        "means",
        "scales",
        "intercept",
        "p_hi",
        "p_lo",
        "thresholds",
        "features",
        "calibration_hash",
        "calibration_ids",
    ):
        assert changed[key] == model[key], key
    assert "kind:held-out-only-kind" not in changed["features"]
    assert not approver.can_auto(changed)

    # Zero held-out writes never enables auto even with min_writes=1; 19 requires lower minimum.
    _, _, zero_heldout, _ = _fit(tmp_path / "zero-heldout", [_row(i, True) for i in range(20)])
    assert zero_heldout["metrics"]["held_out"]["scored_writes"] == 0
    assert not approver.can_auto(zero_heldout, min_writes=1)
    _, _, nineteen_heldout, _ = _fit(
        tmp_path / "nineteen-heldout",
        [_row(i, True, "calibration" if i < 20 else "held_out") for i in range(39)],
    )
    assert nineteen_heldout["metrics"]["held_out"]["scored_writes"] == 19
    assert not approver.can_auto(nineteen_heldout)
    assert approver.can_auto(nineteen_heldout, min_writes=1)


def test_neighbor_features_cross_experiment_splits_and_production_override():
    first = _row(0, True, item_id="shared")
    sibling = _row(1, True, item_id="shared")
    sibling["group_id"] = "exp:another-run:shared"
    negative = _row(2, False)
    negative["embedding"] = [0.8, 0.6, 0]
    held = _row(3, True, "held_out")
    vote, similarity = approver.neighbor_features(first, [first, sibling, negative, held])
    assert vote == 0
    assert similarity == pytest.approx(0.8)
    assert approver.neighbor_features(first, [first, sibling, held]) == (0.5, 0.0)
    cal = [_row(i, i <= 8) for i in range(1, 11)]
    for i, row in enumerate(cal, start=1):
        row["id"] = f"id-{i:02d}"
        row["embedding"] = [1, 0, 0]
    assert approver.neighbor_features(first, cal) == approver.neighbor_features(first, cal[::-1])
    # Eight, not ten, equally similar examples contribute: id-01..id-08 are True (1.0 vs 0.8).
    assert approver.neighbor_features(first, cal) == (1.0, 1.0)

    # Same item in different experiments cannot span calibration and held-out splits.
    cross_held = _row(1, True, "held_out", item_id="shared")
    cross_held["group_id"] = "exp:another-run:shared"
    with pytest.raises(AdmissionError, match="cannot span"):
        approver.select_examples([first, cross_held], BACKEND, DEFAULT_EMBEDDER)

    # Production review feedback replaces experiment training influence for True, False, and None.
    for label in (True, False, None):
        original = _row(0, True, item_id="shared")
        review = _row(1, False, item_id="shared")
        review.update(memory_id="reviewed-memory", source_type="review", label=label)
        selected = approver.select_examples([original, review], BACKEND, DEFAULT_EMBEDDER)
        assert [r["label"] for r in selected] == ([] if label is None else [label])
        assert all(r["split"] == memory_split("reviewed-memory") for r in selected)
        review["embedding"] = original["embedding"]
        assert approver.neighbor_features(original, [review]) == (0.5, 0.0)


def test_scoring_guardrails_unanswered_gates_and_model_integrity(tmp_path):
    _, store, model, _ = _fit(tmp_path / "main")
    examples = store.read_examples()
    forced_high = approver.seal(
        {
            **model,
            "weights": [0.0] * len(model["weights"]),
            "intercept": 100,
            "p_hi": 0.8,
            "p_lo": 0.2,
        }
    )
    forced_low = approver.seal(
        {
            **model,
            "weights": [0.0] * len(model["weights"]),
            "intercept": -100,
            "p_hi": 0.8,
            "p_lo": 0.2,
        }
    )

    # Any unanswered judge gate forces review regardless of high or low score.
    for gate in ("generalizable", "enforced", "rule_supported", "grounded"):
        incomplete = _row(999, True, "production", unanswered=(gate,))
        incomplete["label"] = None
        assert incomplete["gates"][BACKEND][gate] is None
        assert incomplete["judge_action"] == "review"
        for forced in (forced_high, forced_low):
            result = approver.score(forced, incomplete, examples)
            assert (result["action"], result["reasons"]) == (
                "review",
                ["judge gate answers are incomplete"],
            )

    draft = _row(999, True, "production")
    draft["label"] = None
    assert approver.score(forced_low, draft, examples)["action"] == "discard"
    assert approver.score(model, draft, examples)["action"] == "write"
    assert approver.score(forced_high, draft, examples)["action"] == "write"

    # Rule-unsupported discard, missing gate review, similarity floor, corrupt and stale checks.
    unsupported = copy.deepcopy(draft)
    unsupported["gates"][BACKEND]["rule_supported"] = 0
    assert approver.score(forced_high, unsupported, examples)["action"] == "discard"
    missing = copy.deepcopy(draft)
    missing["gates"][BACKEND].pop("rule_supported")
    missing["gates"][BACKEND]["grounded"] = 0.5  # Judge's other uncertainty cannot hide absence.
    assert approver.score(forced_high, missing, examples)["action"] == "review"
    distant = {**draft, "embedding": [0, 0, 1]}
    result = approver.score(forced_high, distant, examples)
    assert result["score"] > 0.99
    assert result["action"] == "review"
    assert result["max_similarity"] == 0
    assert "similarity" in result["reasons"][0]
    corrupt = copy.deepcopy(model)
    corrupt["weights"][0] += 1
    with pytest.raises(AdmissionError, match="hash mismatch"):
        approver.score(corrupt, draft, examples)
    assert not approver.can_auto(corrupt)
    stale = copy.deepcopy(examples)
    stale[0]["draft_hash"] = "changed"
    with pytest.raises(AdmissionError, match="examples changed"):
        approver.score(model, draft, stale)
    flipped = copy.deepcopy(examples)
    flipped[0]["label"] = not flipped[0]["label"]
    with pytest.raises(AdmissionError, match="examples changed"):
        approver.score(model, draft, flipped)

    # Unanswered gates on calibration/held-out positives cannot set or pass the write cut.
    unanswered_rows = [
        _row(
            i,
            bool(i % 2),
            "calibration" if i < 30 else "held_out",
            unanswered=("enforced",) if i % 2 else (),
        )
        for i in range(80)
    ]
    _, _, unanswered_model, _ = _fit(tmp_path / "unanswered", unanswered_rows)
    assert unanswered_model["p_hi"] == 1.01  # No complete calibration draft was worth writing.
    assert unanswered_model["metrics"]["held_out"]["actions"] == {
        "write": 0,
        "review": 25,
        "discard": 25,
    }
    assert not approver.can_auto(unanswered_model)


def test_latest_review_precedence_dedup_and_replay_ordering(tmp_path):
    # Latest review overrides earlier actions without duplicate fit weight and preserves split.
    cfg = Config(home=tmp_path / "dedup" / "production")
    store = AdmissionStore(cfg)
    first = {**_row(1, True), "memory_id": "memory-one", "source": "action-1", "id": "action-1"}
    final = {**first, "source": "action-2", "id": "action-2", "label": False, "split": "held_out"}
    write_jsonl(store.examples_path, [first, first, final, final])
    effective = store.read_examples()
    assert len(effective) == 1
    assert effective[0]["label"] is False
    assert effective[0]["split"] == memory_split("memory-one")
    assert effective[0]["group_id"] == "memory:memory-one"
    rows = [_row(i, bool(i % 2)) for i in range(10)]
    write_jsonl(store.examples_path, [*rows, first, first, final])
    model = fit_approver(cfg, backend=BACKEND, embedder=DEFAULT_EMBEDDER)
    write_jsonl(store.examples_path, [*rows, final])
    deduplicated = fit_approver(cfg, backend=BACKEND, embedder=DEFAULT_EMBEDDER)
    assert deduplicated == model
    unclear = {**final, "label": None, "source": "action-3", "id": "action-3"}
    write_jsonl(store.examples_path, [unclear], append=True)
    assert store.read_examples()[-1]["label"] is None

    # Replayed older actions (both timestamped and untimestamped) never replace the latest review.
    replay_store = AdmissionStore(Config(home=tmp_path / "replay" / "production"))
    older = {
        **_row(1, True),
        "memory_id": "memory",
        "id": "action-old",
        "source": "action-old",
        "reviewed_at": "2026-01-01T00:00:00+00:00",
    }
    newer = {
        **older,
        "id": "action-new",
        "source": "action-new",
        "label": False,
        "reviewed_at": "2026-01-02T00:00:00+00:00",
    }
    write_jsonl(replay_store.examples_path, [newer, older, newer, older])
    assert replay_store.read_examples()[0]["label"] is False
    # Without timestamps, duplicate retries also keep the unique action insertion order.
    older.pop("reviewed_at")
    newer.pop("reviewed_at")
    write_jsonl(replay_store.examples_path, [older, newer, older])
    assert replay_store.read_examples()[0]["label"] is False


def test_store_permissions_jsonl_safety_symlinks_and_locking(tmp_path):
    # Private permissions (0700/0600), atomic append, day store validation, and torn JSONL refusal.
    cfg = Config(home=tmp_path / "perms" / "production")
    store = AdmissionStore(cfg)
    assert store.read_state() == {"mode": "shadow", "watermark": None, "approver_version": None}
    assert store.read_approver() == {}
    store.write_state(watermark="2026-01-01T00:00:00Z")
    store.write_approver({"private": "data"})
    write_jsonl(store.examples_path, [_row(0, True)])
    store.examples_path.chmod(0o644)
    write_jsonl(store.examples_path, [_row(1, False)], append=True)
    store.examples_path.write_text(store.examples_path.read_text().rstrip("\n"))
    write_jsonl(store.examples_path, [_row(2, True)], append=True)
    assert len(store.read_examples()) == 3
    day = store.day("2026-01-01")
    day.create({"questions_version": "questions_v4"})
    day.write_projection("item", "PRIVATE PROJECTION")
    day.write_jsonl(day.drafts_path, [{"item_id": "item"}])
    day.update_run(done=True)
    for path in [cfg.home, store.root, *(store.root.rglob("*"))]:
        assert path.stat().st_mode & 0o777 == (0o700 if path.is_dir() else 0o600), path
    with pytest.raises(AdmissionError, match="YYYY-MM-DD"):
        store.day("../escape")
    with pytest.raises(AdmissionError, match="YYYY-MM-DD"):
        store.day("2026-02-30")
    store.examples_path.write_text('{"torn":')
    with pytest.raises(AdmissionError, match="invalid admission JSONL"):
        store.read_examples()
    with pytest.raises(AdmissionError, match="invalid admission JSONL"):
        write_jsonl(store.examples_path, [_row(2, True)], append=True)

    # Unicode line separators (U+2028/U+0085) inside JSONL fields must not split a row.
    sep_store = AdmissionStore(Config(home=tmp_path / "line-sep" / "production"))
    write_jsonl(sep_store.examples_path, [{**_row(0, True), "note": "one\u2028two\u0085three"}])
    write_jsonl(sep_store.examples_path, [_row(1, False)], append=True)
    assert len(sep_store.read_examples()) == 2

    # Symlinked day projections directory is refused before chmod or creation.
    linked_store = AdmissionStore(Config(home=tmp_path / "linked-day" / "production"))
    linked_day = linked_store.day("2026-01-01")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    elsewhere.chmod(0o755)
    linked_day.root.mkdir(mode=0o700)
    linked_day.projections_dir.symlink_to(elsewhere, target_is_directory=True)
    with pytest.raises(AdmissionError, match="symbolic links"):
        linked_day.create({"questions_version": "questions_v4"})
    assert elsewhere.stat().st_mode & 0o777 == 0o755
    assert not linked_day.exists()

    # Concurrent admission command lock is refused immediately and lock file stays 0600.
    lock_cfg = Config(home=tmp_path / "lock" / "production")
    with (
        _locked(lock_cfg),
        pytest.raises(JudgeError, match="another admission command is running"),
        _locked(lock_cfg),
    ):
        pytest.fail("two admission commands held the lock together")
    with _locked(lock_cfg) as locked_store:
        assert (locked_store.root / ".lock").stat().st_mode & 0o777 == 0o600

    # Cross-split siblings, non-object state JSON, and symlinked approver.json fail closed.
    first = _row(0, True, item_id="same")
    held = _row(1, True, "held_out", item_id="same")
    with pytest.raises(AdmissionError, match="cannot span"):
        _fit(tmp_path / "cross-split", [first, held])
    bad_store = AdmissionStore(Config(home=tmp_path / "bad-json"))
    bad_store.state_path.write_text("[]")
    with pytest.raises(AdmissionError, match="expected an admission object"):
        bad_store.read_state()
    target = tmp_path / "must-not-overwrite"
    target.write_text("unchanged")
    bad_store.approver_path.symlink_to(target)
    with pytest.raises(AdmissionError, match="symbolic links"):
        bad_store.write_approver({"changed": True})
    assert target.read_text() == "unchanged"


def test_embedder_validation_egress_redaction_and_vector_checks(monkeypatch):
    # Spec format validation.
    for bad_spec in ("llamacpp:nomic", "ollama:", "ollama:   ", "nomic-embed-text"):
        with pytest.raises(AdmissionError, match="embedder must be ollama:<model>"):
            make_embedder(bad_spec)

    # Remote host refusal and projection/state exclusion on loopback embedder.
    with monkeypatch.context() as mp:
        mp.delenv("AGENT_MEMORY_JUDGE_ALLOW_REMOTE", raising=False)
        mp.setattr(endpoints, "OLLAMA_HOST", "https://not-local.invalid")
        calls = _mock_embed(mp)
        with pytest.raises(EgressError, match="non-loopback"):
            make_embedder()
        assert calls == []
        mp.setattr(endpoints, "OLLAMA_HOST", "http://localhost:11434")
        embed = make_embedder()
        assert embed.name == DEFAULT_EMBEDDER
        assert embed.embed(
            {
                "rule": "Keep the lesson.",
                "kind": "process",
                "claims": [{"text": "Supported claim.", "cited": [1], "projection": "NOT SENT"}],
                "projection": "NOT SENT",
                "state": "NOT SENT",
            }
        ) == [1, 0, 0]
        assert "NOT SENT" not in json.dumps(calls)
        assert "Supported claim." in calls[0][1]["input"]

    # HTTP error redaction and wrong embedding vector count payloads.
    with monkeypatch.context() as mp:
        mp.setattr(endpoints, "OLLAMA_HOST", "http://localhost:11434")
        secret = "PRIVATE_EMBED_LESSON_SENTINEL"

        def raise_http(*args, **kwargs):
            raise endpoints.HttpStatusError(
                f"HTTP 500 echoing {secret}", 500, detail=f"echoed {secret}"
            )

        mp.setattr(endpoints, "post_json", raise_http)
        with pytest.raises(AdmissionError, match="admission embedding request failed") as exc_info:
            make_embedder().embed({"rule": f"Never echo {secret}."})
        assert secret not in str(exc_info.value)

        for bad_payload in (
            {"embeddings": []},
            {"embeddings": [[1.0, 0.0], [0.0, 1.0]]},
            {"embeddings": "not-a-list"},
        ):
            mp.setattr(
                endpoints, "post_json", lambda *args, payload=bad_payload, **kwargs: (payload, 1.0)
            )
            with pytest.raises(AdmissionError, match="exactly one vector"):
                make_embedder().embed({"rule": "Use pytest."})

        # Invalid embedding vectors (empty, NaN, inf, non-numeric, bool).
        for vector in ([], [math.nan], [math.inf], ["text"], [True]):
            mp.setattr(
                endpoints,
                "post_json",
                lambda *args, vec=vector, **kwargs: ({"embeddings": [vec]}, 0),
            )
            with pytest.raises(AdmissionError, match="embedding"):
                make_embedder().embed({"rule": "A rule."})


def test_no_labels_or_bad_inputs_disable_previously_enabled_auto(tmp_path):
    cfg, store, model, rows = _fit(tmp_path)
    store.write_state(mode="auto", approver_version=model["version"])
    write_jsonl(store.examples_path, [])
    with pytest.raises(AdmissionError, match="no human-labeled calibration"):
        fit_approver(cfg, backend=BACKEND, embedder=DEFAULT_EMBEDDER)
    assert store.read_state()["mode"] == "shadow"
    assert store.read_state()["approver_version"] is None
    assert not approver.can_auto({})
    write_jsonl(store.examples_path, rows)
    rows[0]["embedding"] = [1, 0]
    write_jsonl(store.examples_path, rows)
    with pytest.raises(AdmissionError, match="dimensions"):
        fit_approver(cfg, backend=BACKEND, embedder=DEFAULT_EMBEDDER)
    assert store.read_state()["mode"] == "shadow"
    for row in rows:
        row["embedding"] = [1, 0, 0]
    rows[0]["judge_thresholds"][BACKEND]["faithful"] = 0.8
    write_jsonl(store.examples_path, rows)
    with pytest.raises(AdmissionError, match="conflicting frozen"):
        fit_approver(cfg, backend=BACKEND, embedder=DEFAULT_EMBEDDER)


def test_review_band_decision_and_scoring_embedder_or_dimension_mismatch(tmp_path):
    def custom_row(i: int, label: bool, p_gate: float, embedding: list[float]) -> dict[str, Any]:
        answers: dict[str, Any] = {
            gate: {"probabilities": {"yes": p_gate, "no": 1.0 - p_gate}}
            for gate in ("grounded", "faithful", "rule_supported")
        }
        answers["generalizable"] = {"probabilities": {"0": 0.05, "1": 0.9, "2": 0.05}}
        answers["enforced"] = {"probabilities": {"none": 0.95, "tooling": 0.05}}
        return example_for(
            {
                "rule": f"Band lesson {i}.",
                "kind": "project_fact",
                "claims": [{"text": "A synthetic claim.", "cited": [1]}],
            },
            {"item_id": f"band-{i}", "caller": "human"},
            {
                "run_id": "synthetic",
                "backend": BACKEND,
                "answers": answers,
                "thresholds": DEFAULT_THRESHOLDS,
                "projection_hash": f"projection-band-{i}",
                "draft_hash": f"draft-band-{i}",
            },
            embedding,
            source=f"exp/synthetic/band-{i}/drafter",
            label=label,
            split="calibration",
        )

    rows = [
        *(custom_row(i, True, 0.98, [1.0, 0.0, 0.0]) for i in range(10)),
        custom_row(10, True, 0.68, [0.0, 1.0, 0.0]),
        *(custom_row(i, False, 0.90, [0.99, 0.14, 0.0]) for i in range(11, 16)),
        *(custom_row(i, False, 0.10, [0.0, 1.0, 0.0]) for i in range(16, 26)),
    ]
    _, store, model, _ = _fit(tmp_path, rows)
    examples = store.read_examples()
    assert 0.0 < model["p_lo"] < model["p_hi"] < 1.0

    mid_draft = custom_row(999, True, 0.90, [0.99, 0.14, 0.0])
    mid_draft["label"] = None
    mid_draft["split"] = "production"
    result = approver.score(model, mid_draft, examples)
    assert model["p_lo"] <= result["score"] < model["p_hi"]
    assert (result["action"], result["reasons"]) == (
        "review",
        ["admission score is inside the review band"],
    )

    with pytest.raises(AdmissionError, match="scoring embedder does not match"):
        approver.score(model, {**mid_draft, "embedder": "ollama:other-embedder"}, examples)
    with pytest.raises(AdmissionError, match="scoring embedding dimensions do not match"):
        approver.score(model, {**mid_draft, "embedding": [1.0, 0.0]}, examples)
