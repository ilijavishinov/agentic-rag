"""Keeping an old graph from answering with passages that no longer exist."""

from __future__ import annotations

from agentic_rag.domain import SearchHit
from agentic_rag.retrieval.base import Retriever, SearchQuery
from agentic_rag.retrieval.corpus import Corpus
from agentic_rag.tracing import Technique, stage, table


class CurrentGraph(Retriever):
    """Checks every result of a graph against the index.

    The graph is updated by a command of its own, because that costs model calls. Until then, it
    may hold removed or changed passages, and old access rules. Only the index decides: a passage
    it does not have in the same words is dropped, and its own access rules and dates apply.
    """

    def __init__(self, graph: Retriever, corpus: Corpus) -> None:
        self._graph = graph
        self._corpus = corpus

    def search(self, query: SearchQuery) -> list[SearchHit]:
        with stage(Technique.GRAPH) as this:
            found = self._graph.search(query)
            pairs = [(self._corpus.current(hit.chunk), hit.score) for hit in found]
            hits = [SearchHit(c, score) for c, score in pairs if c is not None and query.allows(c)]
            this.note(f"{len(hits)} matches", results=table(hits))
            if outdated := sum(chunk is None for chunk, _ in pairs):
                this.note(outdated=f"{outdated} passages are no longer in the index")
            return hits
