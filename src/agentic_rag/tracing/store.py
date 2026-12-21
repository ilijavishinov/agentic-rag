"""Keeping traces and the opinions about them, in one SQLite file."""

from __future__ import annotations

import json
import secrets
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

_SCHEMA = """
CREATE TABLE IF NOT EXISTS traces (
    id TEXT PRIMARY KEY,
    asked_at TEXT NOT NULL,
    workflow TEXT NOT NULL,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    answered INTEGER NOT NULL,
    error TEXT NOT NULL,
    reader TEXT NOT NULL,
    stages TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS feedback (
    trace_id TEXT PRIMARY KEY REFERENCES traces(id),
    given_at TEXT NOT NULL,
    helpful INTEGER NOT NULL,
    comment TEXT NOT NULL
);
"""


STOPPED = "Stopped, because nobody was waiting for the answer any more"
"""The error of a run that ended because the reader left. Not a problem of the answer."""


@dataclass(frozen=True, slots=True)
class Trace:
    """One question from start to end."""

    id: str
    asked_at: datetime
    workflow: str
    question: str
    answer: str
    answered: bool
    stages: list[dict[str, Any]]
    error: str = ""
    reader: str = ""
    helpful: bool | None = None
    """What the user thought. `None` if they did not say."""
    comment: str = ""


def new_trace_id() -> str:
    return secrets.token_hex(4)


class TraceStore:
    """Opens the file for each operation, because every question runs in a thread of its own.

    A trace holds questions, answers and whole prompts, also from restricted documents. The file is
    as confidential as the most confidential document.
    """

    def __init__(self, path: Path) -> None:
        self._path = path

    def save(self, trace: Trace) -> None:
        with self._transaction() as connection:
            connection.execute(
                "INSERT INTO traces VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    trace.id,
                    trace.asked_at.isoformat(timespec="seconds"),
                    trace.workflow,
                    trace.question,
                    trace.answer,
                    trace.answered,
                    trace.error,
                    trace.reader,
                    json.dumps(trace.stages, ensure_ascii=False),
                ),
            )

    def rate(self, trace_id: str, helpful: bool, comment: str = "") -> bool:
        """Returns `False` if there is no such trace. A second opinion replaces the first."""
        now = datetime.now().isoformat(timespec="seconds")
        with self._transaction() as connection:
            known = connection.execute("SELECT 1 FROM traces WHERE id = ?", (trace_id,)).fetchone()
            if known:
                connection.execute(
                    "INSERT OR REPLACE INTO feedback VALUES (?, ?, ?, ?)",
                    (trace_id, now, helpful, comment),
                )
        return known is not None

    def get(self, trace_id: str) -> Trace | None:
        return next(self._select("WHERE traces.id = ?", trace_id), None)

    def recent(self, limit: int = 20) -> list[Trace]:
        return list(self._select("ORDER BY asked_at DESC, traces.rowid DESC LIMIT ?", limit))

    def since(self, days: int) -> list[Trace]:
        start = (datetime.now() - timedelta(days=days)).isoformat(timespec="seconds")
        return list(self._select("WHERE asked_at >= ? ORDER BY asked_at", start))

    def _select(self, condition: str, value: str | int) -> Iterator[Trace]:
        with self._transaction() as connection:
            rows = connection.execute(
                f"""SELECT id, asked_at, workflow, question, answer, answered, stages, error,
                           reader, helpful, comment
                    FROM traces LEFT JOIN feedback ON trace_id = id {condition}""",
                (value,),
            ).fetchall()
        for row in rows:
            yield Trace(
                id=row[0],
                asked_at=datetime.fromisoformat(row[1]),
                workflow=row[2],
                question=row[3],
                answer=row[4],
                answered=bool(row[5]),
                stages=json.loads(row[6]),
                error=row[7],
                reader=row[8],
                helpful=None if row[9] is None else bool(row[9]),
                comment=row[10] or "",
            )

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self._path)) as connection, connection:
            connection.executescript(_SCHEMA)
            yield connection
