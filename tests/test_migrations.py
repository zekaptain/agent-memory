from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import uuid4

import duckdb
import pytest

from agent_memory import db
from agent_memory.db import AgentMemoryError, Migration, available_migrations, initialize_home
from tests.support import seed_migrations_through


def test_initial_migrations_and_idempotent_reinit(cfg, con):
    shipped = available_migrations()
    assert shipped[0].label == "0001_init"

    rows = con.execute("SELECT version, name, checksum FROM schema_migrations").fetchall()
    assert rows == [(m.version, m.name, m.checksum) for m in shipped]

    token = cfg.token_path.read_text()
    result = initialize_home(cfg)
    assert result.applied == []
    assert not result.created_token
    assert cfg.token_path.read_text() == token


def test_edited_and_unknown_applied_migrations_are_refused(con):
    with duckdb.connect(":memory:") as fresh:
        fresh.execute(db._BOOTSTRAP)
        fresh.execute(
            "INSERT INTO schema_migrations (version, name, checksum) VALUES (1, 'init', 'deadbeef')"
        )
        with pytest.raises(AgentMemoryError, match="changed after it was applied"):
            db.migrate(fresh)

    con.execute(
        "INSERT INTO schema_migrations (version, name, checksum) VALUES (9999, 'future', ?)",
        ["0" * 64],
    )
    with pytest.raises(AgentMemoryError, match="does not know about"):
        db.migrate(con)


def test_migration_atomicity_and_append_only_guards_after_alter(con):
    shipped = available_migrations()
    next_version = max(m.version for m in shipped) + 1

    broken = Migration(
        next_version,
        "broken",
        "CREATE TABLE half_done (x INTEGER);\nSELECT error('boom');\n",
    )
    with pytest.raises(duckdb.Error, match="boom"):
        db.migrate(con, migrations=[*shipped, broken])
    assert (
        con.execute(
            "SELECT count(*) FROM duckdb_tables() WHERE table_name = 'half_done'"
        ).fetchone()[0]
        == 0
    )
    assert [r[0] for r in con.execute("SELECT version FROM schema_migrations").fetchall()] == [
        m.version for m in shipped
    ]

    extra = Migration(
        next_version,
        "extra",
        "ALTER TABLE events ADD COLUMN extra VARCHAR;\n",
    )
    assert db.migrate(con, migrations=[*shipped, extra]) == [extra]
    assert db.migrate(con, migrations=[*shipped, extra]) == []
    con.execute(
        "INSERT INTO sessions (session_id, agent_id, capture_completeness, started_at) "
        "VALUES (uuidv7(), 'human', 'full', now())"
    )
    with pytest.raises(duckdb.Error, match="sessions is append-only"):
        con.execute("UPDATE sessions SET model = 'x'")


@pytest.fixture
def legacy():
    with duckdb.connect(":memory:") as con:
        con.execute("LOAD fts")
        con.execute(db._BOOTSTRAP)
        migration = available_migrations()[0]
        con.execute(migration.sql)
        con.execute(
            "INSERT INTO schema_migrations(version, name, checksum) VALUES (?, ?, ?)",
            [migration.version, migration.name, migration.checksum],
        )
        yield con


def legacy_memory(con, *, supersedes=None, trust="agent", day=0):
    mid = str(uuid4())
    con.execute(
        "INSERT INTO memories "
        "(memory_id, scope, type, content, content_hash, trust_level, supersedes, created_at) "
        "VALUES (?, 'legacy', 'fact', 'synthetic', ?, ?, ?, ?)",
        [mid, mid, trust, supersedes, datetime(2025, 1, 1, tzinfo=UTC) + timedelta(days=day)],
    )
    return mid


def test_legacy_replacement_reconstruction_trusted_and_explicit_approval(legacy):
    trusted_old = legacy_memory(legacy)
    trusted_new = legacy_memory(legacy, supersedes=trusted_old, day=1)
    legacy.execute(
        "INSERT INTO memory_actions(action_id, memory_id, action, actor, created_at) "
        "VALUES (?, ?, 'retire', 'test', ?)",
        [str(uuid4()), trusted_new, datetime(2025, 1, 3, tzinfo=UTC)],
    )

    approved_old = legacy_memory(legacy)
    approved_new = legacy_memory(legacy, supersedes=approved_old, trust="tool", day=1)
    approval = str(uuid4())
    legacy.execute(
        "INSERT INTO memory_actions(action_id, memory_id, action, actor, created_at) "
        "VALUES (?, ?, 'approve', 'test', ?)",
        [approval, approved_new, datetime(2025, 1, 3, tzinfo=UTC)],
    )

    db.migrate(legacy)
    replacements = {
        (pred, succ): (ev_id, method)
        for pred, succ, ev_id, method in legacy.execute(
            "SELECT predecessor_id::VARCHAR, successor_id::VARCHAR, "
            "evidence_action_id::VARCHAR, method FROM memory_replacements"
        ).fetchall()
    }
    assert set(replacements) == {(trusted_old, trusted_new), (approved_old, approved_new)}
    assert replacements[(trusted_old, trusted_new)][1] == "legacy_trusted_at_creation"
    assert replacements[(approved_old, approved_new)] == (approval, "legacy_explicit_approval")
    statuses = dict(
        legacy.execute("SELECT memory_id::VARCHAR, status FROM memory_status").fetchall()
    )
    assert statuses == {
        trusted_old: "superseded",
        trusted_new: "retired",
        approved_old: "superseded",
        approved_new: "active",
    }
    assert legacy.execute(
        "SELECT action_id::VARCHAR FROM memory_actions WHERE action = 'approve'"
    ).fetchall() == [(approval,)]
    evidence_ids = {
        row[0]
        for row in legacy.execute(
            "SELECT json_extract_string(metadata::JSON, '$.legacy_evidence.memory_id') "
            "FROM memory_actions WHERE action = 'propose_correction'"
        ).fetchall()
    }
    assert evidence_ids == {trusted_new, approved_new}
    assert db.migrate(legacy) == []


def test_ambiguous_legacy_migration_blocks_before_new_schema(legacy):
    old = legacy_memory(legacy)
    legacy_memory(legacy, supersedes=old, trust="tool", day=1)
    with pytest.raises(AgentMemoryError, match="legacy_acceptance_ambiguous"):
        db.migrate(legacy)
    assert legacy.execute("SELECT version FROM schema_migrations").fetchall() == [(1,)]
    assert (
        legacy.execute(
            "SELECT count(*) FROM duckdb_tables() WHERE table_name = 'memory_replacements'"
        ).fetchone()[0]
        == 0
    )
    assert legacy.execute("SELECT count(*) FROM memories").fetchone()[0] == 2


# The index over memories


def _found(con, query):
    return [
        r[0]
        for r in con.execute(
            "SELECT content FROM (SELECT content, fts_main_memories.match_bm25(memory_id, ?) "
            "AS score FROM memories) WHERE score IS NOT NULL ORDER BY score DESC, content",
            [query],
        ).fetchall()
    ]


def _memory(con, content):
    mid = str(uuid4())
    con.execute(
        "INSERT INTO memories (memory_id, scope, type, content, content_hash, trust_level) "
        "VALUES (?, 'numbers', 'fact', ?, ?, 'agent')",
        [mid, content, mid],
    )


def test_rebuilt_index_finds_numbers_in_memories_old_and_new():
    shipped = available_migrations()
    rebuild = next(m for m in shipped if m.name == "recall_digits")
    with duckdb.connect(":memory:") as con:
        con.execute("LOAD fts")
        seed_migrations_through(con, rebuild.version - 1)
        _memory(con, "Migration 0008 gives a session its start")
        _memory(con, "The legacy checksum is sha1")
        assert _found(con, "0008") == []
        assert _found(con, "sha256") == ["The legacy checksum is sha1"]

        applied = db.migrate(con)
        assert rebuild in applied
        assert _found(con, "0008") == ["Migration 0008 gives a session its start"]
        assert _found(con, "sha256") == []
        assert _found(con, "session") == ["Migration 0008 gives a session its start"]

        _memory(con, "The server listens on port 9494")
        assert _found(con, "9494") == ["The server listens on port 9494"]
        with pytest.raises(duckdb.Error, match="memories is append-only"):
            con.execute("UPDATE memories SET content = 'x'")
        with pytest.raises(duckdb.Error, match="memories is append-only"):
            con.execute("DELETE FROM memories")
        assert _found(con, "9494") == ["The server listens on port 9494"]
