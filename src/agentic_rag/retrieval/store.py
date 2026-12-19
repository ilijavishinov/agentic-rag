"""Persistent storage for chunks and their vectors, in one SQLite file."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np

from agentic_rag.domain import Chunk, Document
from agentic_rag.retrieval.embeddings import Vectors

_SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    fingerprint TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    section TEXT NOT NULL,
    text TEXT NOT NULL,
    vector BLOB NOT NULL
);
"""


class KnowledgeStore:
    """The source of truth. Search indexes are built from it in memory."""

    def __init__(self, path: Path | str = ":memory:") -> None:
        if isinstance(path, Path):
            path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(path)
        self._connection.executescript(_SCHEMA)

    def fingerprints(self) -> dict[str, str]:
        """Document id to the fingerprint it was indexed with."""
        return dict(self._connection.execute("SELECT id, fingerprint FROM documents"))

    def titles(self) -> list[str]:
        rows = self._connection.execute("SELECT title FROM documents ORDER BY title")
        return [title for (title,) in rows]

    def replace(
        self, document: Document, fingerprint: str, chunks: Sequence[Chunk], vectors: Vectors
    ) -> None:
        """Swap in the new version of a document, completely or not at all."""
        with self._connection as transaction:
            transaction.execute("DELETE FROM documents WHERE id = ?", (document.id,))
            transaction.execute(
                "INSERT INTO documents VALUES (?, ?, ?)",
                (document.id, document.title, fingerprint),
            )
            transaction.executemany(
                "INSERT INTO chunks VALUES (?, ?, ?, ?, ?)",
                [
                    (chunk.id, document.id, chunk.section, chunk.text, vector.tobytes())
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
            """SELECT chunks.id, document_id, title, section, text, vector
               FROM chunks JOIN documents ON documents.id = document_id
               ORDER BY document_id, chunks.rowid"""
        ).fetchall()
        chunks = [Chunk(*row[:5]) for row in rows]
        if not chunks:
            return [], np.empty((0, 0), dtype=np.float32)
        return chunks, np.stack([np.frombuffer(row[5], dtype=np.float32) for row in rows])

    def close(self) -> None:
        self._connection.close()
