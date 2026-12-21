"""Declarative per-harness judge rules (legacy outcomes, provenance stripping, exclusions).

Each registered harness declares its legacy outcome vocabulary, provenance block/prefix
rules, and payload keys in one place. Future harnesses that emit canonical
`payload.outcome_status` at capture time work out of the box via `DEFAULT_PROFILE` without
needing edits to `judge/triggers.py`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

EXCLUDED_AGENTS: tuple[str, ...] = ("judge", "admission")

_SYSTEM_BLOCK_RE = re.compile(r"<system-(reminder|notification)>.*?</system-\1>", re.DOTALL)
# A block the inline 4 KiB cut off before its closing tag.
_SYSTEM_UNCLOSED_RE = re.compile(r"<system-(?:reminder|notification)>.*\Z", re.DOTALL)
_SYSTEM_BLOCK_SQL = "'<system-(reminder|notification)>.*?</system-(reminder|notification)>'"


@dataclass(frozen=True)
class HarnessProfile:
    name: str
    completed_outcomes: frozenset[str] = frozenset()
    cancelled_outcomes: frozenset[str] = frozenset()
    provider_errors: frozenset[str] = frozenset()
    interrupted_outcomes: frozenset[str] = frozenset()
    outcome_payload_keys: tuple[str, ...] = ()
    harness_block_re: re.Pattern[str] | None = None
    unclosed_block_re: re.Pattern[str] | None = None
    harness_block_sql: str | None = None
    parent_openings: tuple[str, ...] = ()
    harness_openings: tuple[str, ...] = ()
    harness_exact: frozenset[str] = frozenset()


DROID_PROFILE = HarnessProfile(
    name="factory-droid",
    completed_outcomes=frozenset({"completed"}),
    cancelled_outcomes=frozenset({"cancelled"}),
    provider_errors=frozenset(
        {
            "error",
            "model_provider_unavailable",
            "model_rate_limited",
            "model_authentication_failed",
            "model_usage_exhausted",
            "model_request_rejected",
        }
    ),
    interrupted_outcomes=frozenset(),
    outcome_payload_keys=(),
    harness_block_re=_SYSTEM_BLOCK_RE,
    unclosed_block_re=_SYSTEM_UNCLOSED_RE,
    harness_block_sql=_SYSTEM_BLOCK_SQL,
    # Openings of what remains after the harness blocks are removed. Lowercased prefix match.
    parent_openings=(
        "# task tool invocation",
        "# follow-up instructions",
        "## your assigned feature",
    ),
    harness_openings=(
        "request interrupted by user",
        "request cancelled by user",
        "the user interrupted the agent",
        "background task completed",
        "background execute commands",
        "script output from",
        "[script completed",
        "script toolu_",
        "mcp status:",
        'skill "',
        "[resume the mission]",
        "you've reached your",
    ),
    harness_exact=frozenset({"interrupted"}),
)

OMP_PROFILE = HarnessProfile(
    name="oh-my-pi",
    completed_outcomes=frozenset({"stop", "completed"}),
    cancelled_outcomes=frozenset({"aborted", "session_shutdown"}),
    provider_errors=frozenset({"error"}),
    interrupted_outcomes=frozenset({"interrupted"}),
    outcome_payload_keys=("stop_reason", "result_kind"),
    harness_block_re=_SYSTEM_BLOCK_RE,
    unclosed_block_re=_SYSTEM_UNCLOSED_RE,
    harness_block_sql=_SYSTEM_BLOCK_SQL,
    parent_openings=(),
    harness_openings=(),
    harness_exact=frozenset(),
)


def _merge_regexes(patterns: Iterable[re.Pattern[str] | None]) -> re.Pattern[str] | None:
    unique: list[re.Pattern[str]] = []
    seen: set[str] = set()
    for pat in patterns:
        if pat is None or pat.pattern in seen:
            continue
        seen.add(pat.pattern)
        unique.append(pat)
    if not unique:
        return None
    if len(unique) == 1:
        return unique[0]
    return re.compile("|".join(f"(?:{p.pattern})" for p in unique), re.DOTALL)


def _merge_sql_patterns(sql_literals: Iterable[str | None]) -> str | None:
    unique = list(dict.fromkeys(s for s in sql_literals if s))
    if not unique:
        return None
    if len(unique) == 1:
        return unique[0]
    inner = [s[1:-1] if len(s) >= 2 and s[0] == "'" and s[-1] == "'" else s for s in unique]
    return "'" + "|".join(f"(?:{expr})" for expr in inner) + "'"


def merge_profiles(profiles: Iterable[HarnessProfile], *, name: str = "default") -> HarnessProfile:
    """Return the union of all given harness profiles."""
    items = tuple(profiles)
    return HarnessProfile(
        name=name,
        completed_outcomes=frozenset().union(*(p.completed_outcomes for p in items)),
        cancelled_outcomes=frozenset().union(*(p.cancelled_outcomes for p in items)),
        provider_errors=frozenset().union(*(p.provider_errors for p in items)),
        interrupted_outcomes=frozenset().union(*(p.interrupted_outcomes for p in items)),
        outcome_payload_keys=tuple(
            dict.fromkeys(key for p in items for key in p.outcome_payload_keys)
        ),
        harness_block_re=_merge_regexes(p.harness_block_re for p in items),
        unclosed_block_re=_merge_regexes(p.unclosed_block_re for p in items),
        harness_block_sql=_merge_sql_patterns(p.harness_block_sql for p in items),
        parent_openings=tuple(dict.fromkeys(o for p in items for o in p.parent_openings)),
        harness_openings=tuple(dict.fromkeys(o for p in items for o in p.harness_openings)),
        harness_exact=frozenset().union(*(p.harness_exact for p in items)),
    )


PROFILES: Mapping[str, HarnessProfile] = {
    DROID_PROFILE.name: DROID_PROFILE,
    OMP_PROFILE.name: OMP_PROFILE,
}

DEFAULT_PROFILE: HarnessProfile = merge_profiles(PROFILES.values(), name="default")


def profile_for(agent_id: str | None) -> HarnessProfile:
    """Return the registered profile for `agent_id`, else `DEFAULT_PROFILE`."""
    if not agent_id:
        return DEFAULT_PROFILE
    return PROFILES.get(agent_id, DEFAULT_PROFILE)
