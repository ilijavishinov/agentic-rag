"""Keeps the knowledge store in step with the source documents."""

from __future__ import annotations

import contextvars
import hashlib
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Protocol

from agentic_rag.domain import Chunk, Document
from agentic_rag.ingestion.chunking import Chunker
from agentic_rag.ingestion.guard import DeletionGuard
from agentic_rag.ingestion.source import DocumentSource
from agentic_rag.ingestion.versions import with_validity
from agentic_rag.retrieval.embeddings import Embedder
from agentic_rag.retrieval.store import KnowledgeStore


@dataclass(frozen=True, slots=True)
class IngestionReport:
    added: tuple[str, ...]
    updated: tuple[str, ...]
    deleted: tuple[str, ...]
    unchanged: int


class Describer(Protocol):
    """Writes one line about each chunk, to make it findable without its surroundings."""

    @property
    def version(self) -> str:
        """Changes whenever the same chunk would be described differently."""
        ...

    def __call__(self, document: Document, chunks: Sequence[Chunk]) -> list[str]: ...


class IngestionPipeline:
    """Load, compare, split, describe, embed, store.

    Only documents whose fingerprint changed are processed. The fingerprint also covers the
    chunker, the describer and the embedder, so changing any of them rebuilds everything.
    """

    def __init__(
        self,
        source: DocumentSource,
        chunker: Chunker,
        embedder: Embedder,
        store: KnowledgeStore,
        guard: DeletionGuard | None = None,
        describe: Describer | None = None,
        *,
        threads: int = 4,
    ) -> None:
        self._source = source
        self._chunker = chunker
        self._embedder = embedder
        self._store = store
        self._guard = guard or DeletionGuard()
        self._describe = describe
        self._threads = threads

    def run(self, *, allow_mass_deletion: bool = False) -> IngestionReport:
        stored = self._store.fingerprints()
        documents = {document.id: document for document in with_validity(self._source.load())}
        fingerprints = {key: self._fingerprint(document) for key, document in documents.items()}

        added = tuple(key for key in documents if key not in stored)
        updated = tuple(
            key for key in documents if key in stored and stored[key] != fingerprints[key]
        )
        deleted = tuple(key for key in stored if key not in documents)
        if not allow_mass_deletion:
            self._guard.check(stored=len(stored), deleted=len(deleted))

        # Describing asks a model and takes seconds, so several documents are prepared at once.
        # Each one is stored as soon as it is ready, and a run that stops halfway can continue.
        with ThreadPoolExecutor(self._threads) as pool:
            jobs = {
                key: pool.submit(contextvars.copy_context().run, self._split, documents[key])
                for key in (*added, *updated)
            }
            try:
                for key, job in jobs.items():
                    self._index(documents[key], fingerprints[key], job.result())
            except BaseException:
                pool.shutdown(cancel_futures=True)  # Do not pay for the rest after a failure.
                raise
        self._store.delete(deleted)
        return IngestionReport(
            added=added,
            updated=updated,
            deleted=deleted,
            unchanged=len(documents) - len(added) - len(updated),
        )

    def _split(self, document: Document) -> list[Chunk]:
        chunks = self._chunker.split(document)
        if self._describe is None or not chunks:
            return chunks
        lines = self._describe(document, chunks)
        return [replace(chunk, context=line) for chunk, line in zip(chunks, lines, strict=True)]

    def _index(self, document: Document, fingerprint: str, chunks: list[Chunk]) -> None:
        vectors = self._embedder.embed([chunk.searchable_text for chunk in chunks])
        self._store.replace(document, fingerprint, chunks, vectors, self._embedder.version)

    def _fingerprint(self, document: Document) -> str:
        describer = self._describe.version if self._describe else ""
        recipe = f"{self._chunker.version}|{self._embedder.version}|{describer}"
        reader = f"{document.access}|{document.valid_from}|{document.valid_until}"
        content = "\0".join((recipe, reader, document.title, document.text))
        return hashlib.sha256(content.encode()).hexdigest()
