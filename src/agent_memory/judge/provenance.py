"""Who is speaking (`provenance_v1`): the caller of a session and the author of a user message.

A Droid transcript's `user` role carries three different authors. A person types in a
top-level session. A parent agent writes the opening task and any follow-ups of a spawned
session (workers, reviewers, explorers). The harness injects system reminders, async
completion notices, and interruption markers. Triggers that read "the user's next message"
mean something different in each case, so every user message is tagged before use.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from ..config import Config
from ..db import MemoryClient, sql_literal
from .harnesses import DEFAULT_PROFILE, profile_for
from .store import JudgeError, RunStore, imports_log

PROVENANCE_VERSION = "provenance_v1"

CallerKind = Literal["human", "agent"]
Provenance = Literal["human", "parent_agent", "harness"]

_ROLE = re.compile(r"^\s*([A-Za-z][\w -]{0,40}?)\s*:")

# Re-exported from DEFAULT_PROFILE for callers that inspect the default provenance rules.
PARENT_OPENINGS: tuple[str, ...] = DEFAULT_PROFILE.parent_openings
HARNESS_OPENINGS: tuple[str, ...] = DEFAULT_PROFILE.harness_openings
HARNESS_EXACT: frozenset[str] = DEFAULT_PROFILE.harness_exact


def strip_harness_blocks(text: str | None, *, agent_id: str | None = None) -> tuple[str, int]:
    """The message without its harness blocks (e.g. `<system-reminder>`/`<system-notification>`),
    and how many were removed."""
    if not text:
        return "", 0
    profile = profile_for(agent_id)
    body = text
    removed = 0
    if profile.harness_block_re is not None:
        body, n = profile.harness_block_re.subn("", body)
        removed += n
    if profile.unclosed_block_re is not None:
        body, m = profile.unclosed_block_re.subn("", body)
        removed += m
    return body.strip(), removed


def message_provenance(
    text: str | None, caller_kind: CallerKind, *, agent_id: str | None = None
) -> Provenance:
    body, _ = strip_harness_blocks(text, agent_id=agent_id)
    if not body:
        return "harness"
    profile = profile_for(agent_id)
    head = body[:80].lower()
    if profile.parent_openings and head.startswith(profile.parent_openings):
        return "parent_agent"
    if (profile.harness_openings and head.startswith(profile.harness_openings)) or (
        head in profile.harness_exact
    ):
        return "harness"
    return "parent_agent" if caller_kind == "agent" else "human"


@dataclass(frozen=True)
class Caller:
    """Who started the session: a person, or an agent in another session."""

    kind: CallerKind = "human"
    role: str | None = None  # spawned droid's role from its title prefix, e.g. "worker"
    calling_session_id: str | None = None

    @property
    def label(self) -> str:
        return f"agent:{self.role}" if self.kind == "agent" and self.role else self.kind

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


HUMAN = Caller()


def role_from_title(title: str | None) -> str | None:
    match = _ROLE.match(title or "")
    if not match:
        return None
    return re.sub(r"[\s_]+", "-", match.group(1).strip().lower())


def caller_from_start(entry: Mapping[str, Any]) -> Caller:
    """From a transcript's `session_start` entry, or the session metadata built from one."""
    calling = entry.get("callingSessionId") or entry.get("calling_session_id")
    if not calling:
        return HUMAN
    return Caller(
        kind="agent", role=role_from_title(entry.get("title")), calling_session_id=str(calling)
    )


# The migration from which `session_summary` gives a session's title and its caller.
SUMMARY_MIGRATION = 9
CALLERS_SQL = (
    "SELECT session_id::VARCHAR, harness_session_id, title, calling_session_id FROM session_summary"
)


def require_summary(cfg: Config, client: MemoryClient) -> None:
    """Fail where the database served has not had the migration that puts a session's title
    and caller in `session_summary`. A server started before that migration existed goes on
    serving the older view, so a command asks this before it imports or writes anything."""
    _, applied = client.query(
        f"SELECT 1 FROM schema_migrations WHERE version = {SUMMARY_MIGRATION}"
    )
    if not applied:
        raise JudgeError(
            f"the database served at {cfg.uri} lacks migration {SUMMARY_MIGRATION:04d}: stop "
            f"the server, run mem --home {cfg.home} migrate, and start it again"
        )


def session_callers(cfg: Config, client: MemoryClient) -> dict[str, Caller]:
    """Caller per ledger session id, from the title and the calling session that
    `session_summary` gives: what a transcript import said of the session, else a hook, else
    its row, else its start events. A session the summary names no caller for is read from
    the first line of its transcript where the import log points at one, as for a session
    imported before the adapter kept the caller."""
    require_summary(cfg, client)
    transcripts = {
        Path(row["path"]).stem: Path(row["path"])
        for row in RunStore.read_jsonl(imports_log(cfg))
        if row.get("path")
    }
    _, rows = client.query(CALLERS_SQL)
    out: dict[str, Caller] = {}
    for sid, hsid, title, calling in rows:
        start = {"title": title, "calling_session_id": calling}
        if not calling and hsid in transcripts:
            start.update(_start_entry(transcripts[str(hsid)]))
        out[str(sid)] = caller_from_start(start)
    return out


def session_agents(
    client: MemoryClient,
    *,
    session_ids: Sequence[str] | None = None,
    sessions_table: Literal["session_summary", "sessions"] = "session_summary",
) -> dict[str, str]:
    """Map ledger session_id -> agent_id without altering `CALLERS_SQL` or `session_callers`."""
    if sessions_table not in ("session_summary", "sessions"):
        raise ValueError(f"unsupported sessions table: {sessions_table!r}")
    where = ""
    if session_ids is not None:
        if not session_ids:
            return {}
        ids = ", ".join(sql_literal(sid) for sid in session_ids)
        where = f" WHERE session_id IN ({ids})"
    _, rows = client.query(f"SELECT session_id::VARCHAR, agent_id FROM {sessions_table}{where}")
    return {str(sid): str(agent_id) for sid, agent_id in rows if agent_id}


def _start_entry(path: Path) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as fh:
            first = json.loads(fh.readline())
    except (OSError, ValueError):
        return {}
    if not isinstance(first, dict) or first.get("type") != "session_start":
        return {}
    return {
        "calling_session_id": first.get("callingSessionId"),
        "title": first.get("title"),
    }
