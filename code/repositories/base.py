"""Read-only SQLite connection and parameterized query helpers."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence


def _to_readonly_uri(db_path: Path | str) -> str:
    """Resolve *db_path* and return a SQLite read-only URI."""
    resolved = Path(db_path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"SQLite database not found: {resolved}")
    return f"{resolved.as_uri()}?mode=ro"


@contextmanager
def get_readonly_connection(db_path: Path | str) -> Iterator[sqlite3.Connection]:
    """Open a read-only SQLite connection with ``sqlite3.Row`` and close it on exit."""
    uri = _to_readonly_uri(db_path)
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def fetch_all(
    db_path: Path | str,
    sql: str,
    params: Sequence[Any] | Mapping[str, Any] = (),
) -> list[sqlite3.Row]:
    """Execute a parameterized SELECT query and return all rows."""
    with get_readonly_connection(db_path) as conn:
        cursor = conn.execute(sql, params)
        return cursor.fetchall()


def fetch_one(
    db_path: Path | str,
    sql: str,
    params: Sequence[Any] | Mapping[str, Any] = (),
) -> sqlite3.Row | None:
    """Execute a parameterized SELECT query and return the first row or ``None``."""
    with get_readonly_connection(db_path) as conn:
        cursor = conn.execute(sql, params)
        return cursor.fetchone()


def build_in_placeholders(values: Sequence[Any]) -> str:
    """Return comma-separated ``?`` placeholders for parameterized ``IN`` clauses."""
    if not values:
        raise ValueError("Cannot build SQL IN placeholders for an empty sequence.")
    return ", ".join("?" for _ in values)


def normalize_as_of(as_of: str | date) -> str:
    """Normalize an ``as_of`` cutoff date (``str`` or ``date``) to ISO ``YYYY-MM-DD``."""
    if isinstance(as_of, date):
        return as_of.isoformat()
    return str(as_of)
