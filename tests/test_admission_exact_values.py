"""Unit tests for deterministic exact-value verification on admission lessons."""

from __future__ import annotations

from agent_memory import endpoints
from agent_memory.admission.exact_values import (
    EXACT_VALUES_VERSION,
    check_draft,
    check_exact_values,
    extract_values,
    full_cited_entries,
)


def test_extract_values_and_deterministic_offline_check(monkeypatch):
    def fail_http(*args, **kwargs):
        raise AssertionError("exact-value check must never make an HTTP/model call")

    with monkeypatch.context() as mp:
        mp.setattr(endpoints, "post_json", fail_http)
        projection = (
            "Coding-agent turn.\n"
            "[1] REQUEST (human): Stop mem serve before editing src/agent_memory/db.py.\n"
            '[2] TOOL CALL Execute: {"command": "uv run pytest --tb=short"}\n'
        )
        rule = (
            "Stop `mem serve` before editing src/agent_memory/db.py "
            "and run uv run pytest --tb=short."
        )
        first = check_exact_values(rule, [1, 2], projection)
        second = check_exact_values(rule, [1, 2], projection)
        assert first == second
        assert first["version"] == EXACT_VALUES_VERSION
        assert first["ok"] is True
        assert first["missing"] == []
        assert first["redacted_cited"] is False
        assert first["values"] == [
            "mem serve",
            "src/agent_memory/db.py",
            "uv",
            "pytest",
            "--tb=short",
        ]

        rich_rule = (
            "Set AGENT_MEMORY_JUDGE_ALLOW_REMOTE=1, call LifecyclePlan.remember on "
            "127.0.0.1:9494 with deduplicate=True, edit ~/.factory/hooks.json and "
            "src/agent_memory/admission/ledger.py, pass --shadow (not -i) to `mem admit enable`, "
            "and keep Python 3.12+ lines under 100 chars (e.g. for MEM-9 on 2026-11-10)."
        )
        values = extract_values(rich_rule)
        for expected in (
            "AGENT_MEMORY_JUDGE_ALLOW_REMOTE=1",
            "LifecyclePlan.remember",
            "127.0.0.1:9494",
            "deduplicate=True",
            "~/.factory/hooks.json",
            "src/agent_memory/admission/ledger.py",
            "--shadow",
            "-i",
            "mem admit enable",
            "3.12",
            "100",
            "MEM-9",
            "2026-11-10",
        ):
            assert expected in values
        assert "e.g" not in values
        assert "e.g." not in values

        plain_rule = (
            "Read-only checks leave the 2nd calibration/held_out split and yes/no answers alone."
        )
        assert extract_values(plain_rule) == ["held_out"]


def test_cited_entry_scope_boundaries_and_matching_cases():
    # Missing exact values and citation-only scoping: [3] is uncited.
    scoped_projection = (
        "Coding-agent turn.\n"
        "[1] REQUEST (human): Check port 9494 and src/agent_memory/config.py.\n"
        '[2] TOOL CALL Execute: {"command": "uv run pytest"}\n'
        "[3] ASSISTANT (final): Done with port 9495 and src/agent_memory/db.py.\n"
    )
    scoped = check_exact_values(
        "Use port 9494 and port 9495 with src/agent_memory/db.py.",
        [1],
        scoped_projection,
    )
    assert scoped["ok"] is False
    assert scoped["missing"] == ["9495", "src/agent_memory/db.py"]
    assert scoped["redacted_cited"] is False

    # Entry-number prefix and omitted-calls scaffold tail must not satisfy numbers.
    scaffold_projection = (
        "Coding-agent turn.\n"
        '[2] TOOL CALL Execute: {"command": "git status"}\n'
        "... 4 tool call(s) omitted ...\n"
        "[3] OUTCOME: completed\n"
    )
    entries = full_cited_entries(scaffold_projection, [2])
    assert entries == [(2, 'TOOL CALL Execute: {"command": "git status"}')]
    scaffold = check_exact_values("Expect exit code 2 and retry 4 times.", [2], scaffold_projection)
    assert scaffold["ok"] is False
    assert scaffold["missing"] == ["2", "4"]

    # Full untruncated cited entry past excerpt limit.
    padding = "x" * 500
    long_projection = (
        f"Coding-agent turn.\n[1] TOOL RESULT (ok): {padding} port=9494 file=config.py\n"
    )
    long_result = check_exact_values("Use port=9494 in config.py.", [1], long_projection)
    assert long_result["ok"] is True
    assert long_result["missing"] == []

    # Boundary matching rejects partial identifier, flag, and number matches.
    boundary_projection = (
        "Coding-agent turn.\n"
        '[1] TOOL CALL Execute: {"command": "github --shadow-mode on 2026-11-10"}\n'
    )
    boundary = check_exact_values(
        "Run git with --shadow and exit code 2.", [1], boundary_projection
    )
    assert boundary["ok"] is False
    assert boundary["missing"] == ["git", "--shadow", "2"]

    # JSON-escaped quotes in tool-call lines match unescaped rule text.
    escaped_projection = (
        'Coding-agent turn.\n[1] TOOL CALL Execute: {"command": "git commit -m \\"fix: bug\\""}\n'
    )
    escaped = check_exact_values('Run `git commit -m "fix: bug"`.', [1], escaped_projection)
    assert escaped["ok"] is True
    assert escaped["missing"] == []

    for rule, cited_line, ok in (
        ("Migration 0007 registers admission.", "Applied 0007_admission.sql", True),
        ("Migration 0008 registers admission.", "Applied 0007_admission.sql", False),
        ("Use Python 3.12.", "Using Python 3.12.8", True),
        ("Use Python 3.13.", "Using Python 3.12.8", False),
        ("Keep .env out of the repo.", "Added /repo/.env to gitignore", True),
        ("Use sql_literal for SQL.", "Call my_sql_literal(x)", False),
    ):
        case_projection = f"Coding-agent turn.\n[1] ASSISTANT (final): {cited_line}\n"
        assert check_exact_values(rule, [1], case_projection)["ok"] is ok


def test_redaction_markers_in_cited_uncited_and_rule_text():
    cited_projection = (
        "Coding-agent turn.\n"
        '[1] TOOL CALL Execute: {"command": "API_KEY=[REDACTED:generic_assignment] pytest"}\n'
        "[2] TOOL RESULT (ok): passed on port 9494\n"
    )
    cited = check_exact_values(
        "Set API_KEY=placeholder_token before running pytest.",
        [1],
        cited_projection,
    )
    assert cited["redacted_cited"] is True
    assert cited["missing"] == []
    assert cited["ok"] is True

    uncited_projection = (
        "Coding-agent turn.\n"
        '[1] TOOL CALL Execute: {"command": "API_KEY=[REDACTED:aws_secret]"}\n'
        "[2] TOOL RESULT (ok): server listens on port 9494\n"
    )
    uncited = check_exact_values("Server listens on port 8080.", [2], uncited_projection)
    assert uncited["redacted_cited"] is False
    assert uncited["missing"] == ["8080"]
    assert uncited["ok"] is False

    rule_marker_projection = "Coding-agent turn.\n[1] ASSISTANT (final): Done.\n"
    rule_marker = check_exact_values(
        "Use the synthetic credential [REDACTED:github_token].",
        [1],
        rule_marker_projection,
    )
    assert rule_marker["values"] == []
    assert rule_marker["missing"] == []
    assert rule_marker["ok"] is True


def test_check_draft_claims_and_flat_cited_fallback():
    projection = (
        "Coding-agent turn.\n"
        "[1] REQUEST (human): Check `mem serve`.\n"
        "[2] TOOL RESULT (ok): listening on 127.0.0.1:9494\n"
        "[3] ASSISTANT (final): Secondary port 9999 was unused.\n"
    )
    # Multi-claim citation union across claims.
    draft = {
        "rule": "Start `mem serve` on 127.0.0.1:9494.",
        "kind": "environment",
        "claims": [
            {"text": "Starts mem serve.", "cited": [1]},
            {"text": "Binds 127.0.0.1:9494.", "cited": [2]},
        ],
    }
    claimed = check_draft(draft, projection)
    assert claimed["ok"] is True
    assert claimed["values"] == ["mem serve", "127.0.0.1:9494"]

    # Flat cited list with mixed valid and invalid/non-positive entries (no claims key).
    passing = {
        "lesson": "Start `mem serve` on 127.0.0.1:9494.",
        "cited": [1, "2", 0, -3, "not-an-int", None],
    }
    res_pass = check_draft(passing, projection)
    assert res_pass["ok"] is True
    assert res_pass["missing"] == []
    assert res_pass["values"] == ["mem serve", "127.0.0.1:9494"]

    # Exact value only present in uncited [3] still fails under flat cited fallback.
    failing = {
        "lesson": "Start `mem serve` on port 9999.",
        "cited": [1, 2],
    }
    res_fail = check_draft(failing, projection)
    assert res_fail["ok"] is False
    assert res_fail["missing"] == ["9999"]

    # Invalid-only flat cited entries or missing cited/claims yield no cited evidence.
    empty_cited = {"lesson": "Bind 127.0.0.1:9494.", "cited": [0, -1, "bad"]}
    assert check_draft(empty_cited, projection)["ok"] is False
    assert check_draft({"lesson": "Bind 127.0.0.1:9494."}, projection)["missing"] == [
        "127.0.0.1:9494"
    ]
