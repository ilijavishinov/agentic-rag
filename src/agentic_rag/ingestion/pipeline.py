"""Keeps the knowledge store in step with the source documents."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from agentic_rag.domain import Document
from agentic_rag.ingestion.chunking import Chunker
from agentic_rag.ingestion.guard import DeletionGuard
from agentic_rag.ingestion.source import DocumentSource
from agentic_rag.retrieval.embeddings import Embedder
from agentic_rag.retrieval.store import KnowledgeStore


@dataclass(frozen=True, slots=True)
class IngestionReport:
    added: tuple[str, ...]
    updated: tuple[str, ...]
    deleted: tuple[str, ...]
    unchanged: int


class IngestionPipeline:
    """Load, compare, split, embed, store.

    Only documents whose fingerprint changed are processed. The fingerprint also covers the
    chunker and the embedder, so changing either one rebuilds everything.
    """

    def __init__(
        self,
        source: DocumentSource,
        chunker: Chunker,
        embedder: Embedder,
        store: KnowledgeStore,
        guard: DeletionGuard | None = None,
    ) -> None:
        self._source = source
        self._chunker = chunker
        self._embedder = embedder
        self._store = store
        self._guard = guard or DeletionGuard()

    def run(self, *, allow_mass_deletion: bool = False) -> IngestionReport:
        stored = self._store.fingerprints()
        documents = {document.id: document for document in self._source.load()}
        fingerprints = {key: self._fingerprint(document) for key, document in documents.items()}

        added = tuple(key for key in documents if key not in stored)
        updated = tuple(
            key for key in documents if key in stored and stored[key] != fingerprints[key]
        )
        deleted = tuple(key for key in stored if key not in documents)
        if not allow_mass_deletion:
            self._guard.check(stored=len(stored), deleted=len(deleted))

        for key in (*added, *updated):
            self._index(documents[key], fingerprints[key])
        self._store.delete(deleted)
        return IngestionReport(
            added=added,
            updated=updated,
            deleted=deleted,
            unchanged=len(documents) - len(added) - len(updated),
        )

    def _index(self, document: Document, fingerprint: str) -> None:
        chunks = self._chunker.split(document)
        vectors = self._embedder.embed([chunk.searchable_text for chunk in chunks])
        self._store.replace(document, fingerprint, chunks, vectors)

    def _fingerprint(self, document: Document) -> str:
        recipe = f"{self._chunker.version}|{self._embedder.version}"
        content = "\0".join((recipe, document.title, document.text))
        return hashlib.sha256(content.encode()).hexdigest()
