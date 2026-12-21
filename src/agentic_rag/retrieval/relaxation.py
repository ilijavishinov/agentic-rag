"""A second chance for queries that were too strict."""

from __future__ import annotations

import logging

from agentic_rag.domain import SearchHit
from agentic_rag.retrieval.base import Retriever, SearchQuery
from agentic_rag.tracing import Technique, stage

logger = logging.getLogger(__name__)


class RelaxingRetriever(Retriever):
    """Loosens the query step by step until something is found.

    Required terms are written by a model, which sometimes demands a word that the documents
    never use. An empty result would waste the whole search.
    """

    def __init__(self, inner: Retriever) -> None:
        self._inner = inner

    def search(self, query: SearchQuery) -> list[SearchHit]:
        hits = self._inner.search(query)
        for looser in query.relaxations():
            if hits:
                break
            logger.info("No hits for %r, trying a looser query", query.text)
            wanted = " ".join(looser.required_terms) or "nothing"
            with stage(Technique.RELAXATION, f"Required words now: {wanted}") as this:
                hits = self._inner.search(looser)
                this.note(f"{len(hits)} matches", match=looser.match)
        return hits
