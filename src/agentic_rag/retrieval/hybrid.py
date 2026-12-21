"""Keyword and vector search together."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from agentic_rag.domain import SearchHit
from agentic_rag.retrieval.base import Retriever, SearchQuery
from agentic_rag.retrieval.fusion import ReciprocalRankFusion
from agentic_rag.tracing import Technique, stage, table


@dataclass(frozen=True, slots=True)
class WeightedRetriever:
    retriever: Retriever
    weight: float = 1.0


class HybridRetriever(Retriever):
    """Asks several retrievers the same question and merges their rankings.

    Keyword search is strong on names and numbers, vector search on similar wording.
    """

    def __init__(
        self,
        parts: Sequence[WeightedRetriever],
        fusion: ReciprocalRankFusion | None = None,
        *,
        candidates: int = 20,
    ) -> None:
        if not parts:
            raise ValueError("A hybrid retriever needs at least one part")
        self._parts = list(parts)
        self._fusion = fusion or ReciprocalRankFusion()
        self._candidates = candidates

    def search(self, query: SearchQuery) -> list[SearchHit]:
        # Each part returns more than needed, so a chunk that is only mid-table in both
        # lists still has a chance to win overall.
        wide = query.with_limit(max(query.limit, self._candidates))
        rankings = [(part.weight, part.retriever.search(wide)) for part in self._parts]
        with stage(Technique.FUSION) as this:
            hits = self._fusion.fuse(rankings)[: query.limit]
            weights = ", ".join(f"{weight:g}" for weight, _ in rankings)
            this.note(f"{len(rankings)} lists merged", weights=weights, results=table(hits))
            return hits
