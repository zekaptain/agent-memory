"""Helpers shared by the test modules. Fixtures live in conftest.py."""

from __future__ import annotations

import io
import json
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb

from agent_memory.capture.record import Record


def new_id() -> str:
    return str(uuid.uuid4())


def scalar(con: duckdb.DuckDBPyConnection, sql: str, params: Sequence[Any] = ()) -> Any:
    row = con.execute(sql, list(params)).fetchone()
    if row is None:
        raise AssertionError(f"no rows from: {sql}")
    return row[0]


def insert_rows(
    con: duckdb.DuckDBPyConnection, rows_by_table: Mapping[str, Sequence[Mapping[str, Any]]]
) -> None:
    for table, rows in rows_by_table.items():
        types = dict(
            con.execute(
                "SELECT column_name, data_type FROM duckdb_columns() "
                "WHERE database_name = current_database() AND schema_name = 'main' "
                "AND table_name = ?",
                [table],
            ).fetchall()
        )
        for row in rows:
            cols = list(row)
            collist = ", ".join(f'"{c}"' for c in cols)
            placeholders = ", ".join(
                "?::JSON::VARIANT" if types[c] == "VARIANT" else "?" for c in cols
            )
            values = [
                json.dumps(row[c]) if types[c] == "VARIANT" and row[c] is not None else row[c]
                for c in cols
            ]
            con.execute(f"INSERT INTO {table} ({collist}) VALUES ({placeholders})", values)


@dataclass(frozen=True)
class Chain:
    session_id: str
    user_event: str
    recall_event: str
    answer_event: str
    end_event: str
    memory_id: str
    retrieval_id: str
    now: datetime


class Terminal(io.StringIO):
    """Standard input while a human types at a terminal."""

    def isatty(self) -> bool:
        return True


def by_key(records: Sequence[Record]) -> dict[tuple[str, str], Record]:
    return {(r.kind, r.source_key): r for r in records}


def keys_of(records: Sequence[Record]) -> list[tuple[str, str]]:
    return [(r.kind, r.source_key) for r in records]


def write_jsonl(path: Path, entries: Sequence[Mapping[str, Any] | str]) -> Path:
    lines = [e if isinstance(e, str) else json.dumps(e) for e in entries]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
