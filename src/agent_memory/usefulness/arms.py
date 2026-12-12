"""Named arm specifications and tool-wording profiles for the usefulness experiment."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ..mcp_server import (
    CURATED_MEMORY_INSTRUCTIONS,
    CURATED_MEMORY_TOOL_NAMES,
    HYBRID_LAYERED_INSTRUCTIONS,
    HYBRID_LAYERED_TOOL_NAMES,
    RAW_EVENT_RAG_INSTRUCTIONS,
    RAW_EVENT_RAG_TOOL_NAMES,
    default_tool_wording,
)
from .store import UsefulnessError

Arm = str

DEFAULT_ARMS: tuple[str, ...] = ("memory", "no_memory")
BUILTIN_ARMS: tuple[str, ...] = (
    "no_memory",
    "memory",
    "curated_memory",
    "raw_event_rag",
    "hybrid_layered",
)
VALID_ARMS: tuple[str, ...] = BUILTIN_ARMS

_ARM_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")


@dataclass(frozen=True)
class ArmSpec:
    """Built-in specification for a named experiment arm."""

    name: str
    uses_memory_server: bool
    enabled_tools: tuple[str, ...] | None
    description: str


BUILTIN_ARM_SPECS: Mapping[str, ArmSpec] = {
    "no_memory": ArmSpec(
        name="no_memory",
        uses_memory_server=False,
        enabled_tools=(),
        description="Baseline arm with no memory MCP server attached.",
    ),
    "memory": ArmSpec(
        name="memory",
        uses_memory_server=True,
        enabled_tools=None,
        description="Default memory arm exposing the full registered MCP toolset.",
    ),
    "curated_memory": ArmSpec(
        name="curated_memory",
        uses_memory_server=True,
        enabled_tools=CURATED_MEMORY_TOOL_NAMES,
        description=(
            "Curated-memory arm exposing memory recall, provenance sources, graph, and writes "
            "(no raw-event text search)."
        ),
    ),
    "raw_event_rag": ArmSpec(
        name="raw_event_rag",
        uses_memory_server=True,
        enabled_tools=RAW_EVENT_RAG_TOOL_NAMES,
        description=(
            "Raw-event comparator arm over the same memory set exposing only raw-event search "
            "(recall_events, event_context), cite, and status."
        ),
    ),
    "hybrid_layered": ArmSpec(
        name="hybrid_layered",
        uses_memory_server=True,
        enabled_tools=HYBRID_LAYERED_TOOL_NAMES,
        description=(
            "Hybrid layered arm combining curated memory recall and provenance drill-down with "
            "raw-event search and session context reads."
        ),
    ),
}


def validate_arm_name(arm: Any) -> str:
    """Validate an arm identifier slug (lowercase ASCII, single underscores, no ``__``)."""
    if not isinstance(arm, str) or not _ARM_NAME_RE.fullmatch(arm) or "__" in arm:
        raise UsefulnessError(
            f"invalid arm name {arm!r}: must match ^[a-z][a-z0-9_]{{0,63}}$ without '__'"
        )
    return arm


def normalize_arms(arms: Sequence[Any] | None) -> tuple[str, ...]:
    """Validate and deduplicate a sequence of >= 2 arm names (defaulting to ``DEFAULT_ARMS``)."""
    if arms is None:
        return DEFAULT_ARMS
    if isinstance(arms, str) or not isinstance(arms, Sequence):
        raise UsefulnessError(f"arms must be a sequence of arm names, got {arms!r}")
    out: list[str] = []
    seen: set[str] = set()
    for raw in arms:
        name = validate_arm_name(raw)
        if name in seen:
            raise UsefulnessError(f"duplicate arm name {name!r} in arms list")
        seen.add(name)
        out.append(name)
    if len(out) < 2:
        raise UsefulnessError(f"arms must contain at least 2 distinct arms, got {out!r}")
    return tuple(out)


def default_wording_for_arm(arm: str) -> dict[str, Any] | None:
    """Return the default MCP tool wording dict for a built-in arm, or ``None`` for no-memory."""
    name = validate_arm_name(arm)
    spec = BUILTIN_ARM_SPECS.get(name)
    if spec is None:
        return None
    if not spec.uses_memory_server:
        return None
    if name == "memory":
        return default_tool_wording()
    if name == "curated_memory":
        return default_tool_wording(
            enabled_tools=CURATED_MEMORY_TOOL_NAMES,
            instructions=CURATED_MEMORY_INSTRUCTIONS,
        )
    if name == "raw_event_rag":
        return default_tool_wording(
            enabled_tools=RAW_EVENT_RAG_TOOL_NAMES,
            instructions=RAW_EVENT_RAG_INSTRUCTIONS,
        )
    if name == "hybrid_layered":
        return default_tool_wording(
            enabled_tools=HYBRID_LAYERED_TOOL_NAMES,
            instructions=HYBRID_LAYERED_INSTRUCTIONS,
        )
    return default_tool_wording()


def registered_arms_from_doc(registration: Mapping[str, Any] | None) -> tuple[str, ...]:
    """Return the ordered arm names from a registration document (defaulting to 2-arm legacy)."""
    if registration is None:
        return DEFAULT_ARMS
    raw_arms = registration.get("arms")
    if raw_arms is None:
        return DEFAULT_ARMS
    if isinstance(raw_arms, Mapping):
        order = raw_arms.get("order")
        if isinstance(order, list | tuple) and len(order) >= 2:
            return tuple(str(a) for a in order)
    return DEFAULT_ARMS


def arm_uses_memory_server(
    arm: str,
    registration: Mapping[str, Any] | None = None,
) -> bool:
    """Return True if ``arm`` attaches an isolated trial ``MemoryServer`` over the memory set."""
    if registration is not None:
        raw_arms = registration.get("arms")
        if isinstance(raw_arms, Mapping):
            specs = raw_arms.get("specs")
            if isinstance(specs, Mapping) and arm in specs and isinstance(specs[arm], Mapping):
                return bool(specs[arm].get("uses_memory_server", False))
    builtin = BUILTIN_ARM_SPECS.get(arm)
    if builtin is not None:
        return builtin.uses_memory_server
    return arm != "no_memory"


def is_legacy_two_arm(arms: Sequence[str]) -> bool:
    """Return True iff ``arms`` is exactly the legacy two-arm pair ``memory`` and ``no_memory``."""
    return len(arms) == 2 and set(arms) == {"memory", "no_memory"}
