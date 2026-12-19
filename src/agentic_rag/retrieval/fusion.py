"""Merging several result lists into one."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

from agentic_rag.domain import Chunk, SearchHit


class ReciprocalRankFusion:
    """Scores a chunk by its position in each list: `weight / (k + position)`, summed.

    Positions are used because a BM25 score and a cosine are on different scales and cannot
    be added. A larger `k` makes the difference between first and tenth place smaller.
    """

    def __init__(self, k: int = 60) -> None:
        self._k = k

    def fuse(self, rankings: Sequence[tuple[float, Sequence[SearchHit]]]) -> list[SearchHit]:
        """Takes (weight, hits) pairs and returns every chunk once, best first."""
        scores: dict[str, float] = defaultdict(float)
        chunks: dict[str, Chunk] = {}
        for weight, hits in rankings:
            for position, hit in enumerate(hits, start=1):
                scores[hit.chunk.id] += weight / (self._k + position)
                chunks[hit.chunk.id] = hit.chunk
        ordered = sorted(scores, key=lambda key: (-scores[key], key))
        return [SearchHit(chunks[key], scores[key]) for key in ordered]
