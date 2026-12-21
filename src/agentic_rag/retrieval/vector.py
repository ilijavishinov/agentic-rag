"""Vector search."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from agentic_rag.domain import Chunk, SearchHit
from agentic_rag.retrieval.base import Retriever, SearchQuery
from agentic_rag.retrieval.embeddings import Embedder, Vectors
from agentic_rag.tracing import Technique, stage, table


class VectorRetriever(Retriever):
    """Compares the query with every chunk. Exact, and fast up to about 100,000 chunks."""

    def __init__(self, chunks: Sequence[Chunk], vectors: Vectors, embedder: Embedder) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("Every chunk needs exactly one vector")
        self._chunks = list(chunks)
        self._vectors = vectors
        self._embedder = embedder

    def search(self, query: SearchQuery) -> list[SearchHit]:
        with stage(Technique.VECTORS) as this:
            hits = self._search(query)
            this.note(f"{len(hits)} matches", embedder=self._embedder.version, results=table(hits))
            return hits

    def _search(self, query: SearchQuery) -> list[SearchHit]:
        if not self._chunks:
            return []
        similarities = self._vectors @ self._embedder.embed([query.text])[0]
        hits: list[SearchHit] = []
        for index in np.argsort(-similarities, kind="stable"):
            score = float(similarities[index])
            if len(hits) == query.limit or score <= 0:
                break
            if query.allows(self._chunks[index]):
                hits.append(SearchHit(self._chunks[index], score))
        return hits
