"""Persistent storage for chunks and their vectors, in one SQLite file."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np

from agentic_rag.domain import Chunk, Document
from agentic_rag.retrieval.embeddings import Vectors

_VERSION = 2
_SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    embedding TEXT NOT NULL,
    access TEXT NOT NULL,
    valid_from TEXT NOT NULL,
    valid_until TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    section TEXT NOT NULL,
    text TEXT NOT NULL,
    context TEXT NOT NULL,
    vector BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS choices (name TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


class KnowledgeStore:
    """The source of truth. Search indexes are built from it in memory."""

    def __init__(self, path: Path | str = ":memory:") -> None:
        if isinstance(path, Path):
            path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(path)
        (version,) = self._connection.execute("PRAGMA user_version").fetchone()
        if version != _VERSION:
            # Everything here comes from the documents, so an older layout is simply rebuilt.
            self._connection.executescript(
                "DROP TABLE IF EXISTS chunks; DROP TABLE IF EXISTS documents;"
                f"PRAGMA user_version = {_VERSION};"
            )
        self._connection.executescript(_SCHEMA)

    def fingerprints(self) -> dict[str, str]:
        """Document id to the fingerprint it was indexed with."""
        return dict(self._connection.execute("SELECT id, fingerprint FROM documents"))

    def embeddings(self) -> set[str]:
        """The versions of the embedders that made the vectors. More than one is a problem."""
        return {name for (name,) in self._connection.execute("SELECT embedding FROM documents")}

    def choice(self, name: str) -> str | None:
        """Something the owner decided for this index, so that it need not be repeated."""
        row = self._connection.execute("SELECT value FROM choices WHERE name = ?", (name,))
        return next((value for (value,) in row), None)

    def choose(self, name: str, value: str) -> None:
        with self._connection as transaction:
            transaction.execute("INSERT OR REPLACE INTO choices VALUES (?, ?)", (name, value))

    def replace(
        self,
        document: Document,
        fingerprint: str,
        chunks: Sequence[Chunk],
        vectors: Vectors,
        embedding: str = "",
    ) -> None:
        """Swap in the new version of a document, completely or not at all."""
        access = json.dumps(document.access)
        days = [
            day.isoformat() if day else "" for day in (document.valid_from, document.valid_until)
        ]
        with self._connection as transaction:
            transaction.execute("DELETE FROM documents WHERE id = ?", (document.id,))
            transaction.execute(
                "INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?, ?)",
                (document.id, document.title, fingerprint, embedding, access, *days),
            )
            transaction.executemany(
                "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (
                        chunk.id,
                        document.id,
                        chunk.section,
                        chunk.text,
                        chunk.context,
                        vector.tobytes(),
                    )
                    for chunk, vector in zip(chunks, vectors, strict=True)
                ],
            )

    def delete(self, document_ids: Iterable[str]) -> None:
        with self._connection as transaction:
            transaction.executemany(
                "DELETE FROM documents WHERE id = ?", [(key,) for key in document_ids]
            )

    def load(self) -> tuple[list[Chunk], Vectors]:
        """Every chunk with its vector, in a stable order."""
        rows = self._connection.execute(
            """SELECT vector, chunks.id, document_id, title, section, text, context,
                      access, valid_from, valid_until
               FROM chunks JOIN documents ON documents.id = document_id
               ORDER BY document_id, chunks.rowid"""
        ).fetchall()
        names = ("id", "document_id", "title", "section", "text", "context")
        chunks = [
            Chunk.from_row(
                {
                    **dict(zip(names, row[1:7], strict=True)),
                    "access": json.loads(row[7]),
                    "valid_from": row[8],
                    "valid_until": row[9],
                }
            )
            for row in rows
        ]
        if not chunks:
            return [], np.empty((0, 0), dtype=np.float32)
        return chunks, np.stack([np.frombuffer(row[0], dtype=np.float32) for row in rows])

    def close(self) -> None:
        self._connection.close()
