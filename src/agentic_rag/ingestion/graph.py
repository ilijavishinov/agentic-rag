"""Keeps the graph in step with the knowledge store."""

from __future__ import annotations

import contextvars
import hashlib
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby

from agentic_rag.domain import Chunk
from agentic_rag.ingestion.guard import DeletionGuard
from agentic_rag.ingestion.pipeline import IngestionReport
from agentic_rag.retrieval.graph import GraphIndex
from agentic_rag.retrieval.store import KnowledgeStore


class GraphBuilder:
    """Reads the chunks from the store, so both searches know exactly the same passages.

    This is separate from `IngestionPipeline` because it calls a model for every document. Only
    changed documents are sent again, and a run that stops halfway continues where it was.
    """

    def __init__(
        self,
        store: KnowledgeStore,
        graph: GraphIndex,
        guard: DeletionGuard | None = None,
        *,
        threads: int = 4,
    ) -> None:
        self._store = store
        self._graph = graph
        self._guard = guard or DeletionGuard()
        self._threads = threads

    def run(
        self,
        *,
        allow_mass_deletion: bool = False,
        on_document: Callable[[str], None] = lambda document_id: None,
    ) -> IngestionReport:
        """`on_document` is called with the id of each document that is finished."""
        documents = self._documents()
        stored = self._graph.fingerprints()
        plan = self._compare(documents, stored)
        if not allow_mass_deletion:
            self._guard.check(stored=len(stored), deleted=len(plan.deleted))

        def index(key: str) -> None:
            self._graph.replace(key, self._fingerprint(documents[key]), documents[key])
            on_document(key)

        with ThreadPoolExecutor(self._threads) as pool:
            # DSPy keeps its settings in a context variable, which new threads do not inherit.
            jobs = [
                pool.submit(contextvars.copy_context().run, index, key)
                for key in (*plan.added, *plan.updated)
            ]
            try:
                for job in jobs:
                    job.result()
            except BaseException:
                pool.shutdown(cancel_futures=True)  # Do not pay for the rest after a failure.
                raise
        self._graph.delete(plan.deleted)
        return plan

    def pending(self) -> IngestionReport:
        """What `run` would do now. Costs nothing.

        A graph that is older than the index returns passages that no longer exist.
        """
        return self._compare(self._documents(), self._graph.fingerprints())

    def _documents(self) -> dict[str, list[Chunk]]:
        chunks, _ = self._store.load()
        groups = groupby(chunks, key=lambda chunk: chunk.document_id)
        return {key: list(group) for key, group in groups}

    def _compare(
        self, documents: Mapping[str, Sequence[Chunk]], stored: Mapping[str, str]
    ) -> IngestionReport:
        added = tuple(key for key in documents if key not in stored)
        updated = tuple(
            key
            for key, chunks in documents.items()
            if key in stored and stored[key] != self._fingerprint(chunks)
        )
        deleted = tuple(key for key in stored if key not in documents)
        return IngestionReport(
            added, updated, deleted, unchanged=len(documents) - len(added) - len(updated)
        )

    def _fingerprint(self, chunks: Sequence[Chunk]) -> str:
        parts = [self._graph.version]
        for chunk in chunks:
            # Without the line that a model wrote about the chunk: the graph does not use it.
            row = chunk.to_row() | {"context": ""}
            parts += map(str, row.values())
        return hashlib.sha256("\0".join(parts).encode()).hexdigest()
