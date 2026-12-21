"""Keyword search with BM25."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Sequence

from agentic_rag.domain import Chunk, SearchHit
from agentic_rag.retrieval.base import Retriever, SearchQuery
from agentic_rag.text import tokenize
from agentic_rag.tracing import Technique, stage, table


class KeywordRetriever(Retriever):
    """BM25: rare words count more, repeated words count less each time, long chunks lose.

    `k1` sets how quickly repetition stops helping. `b` sets how strongly length is punished.
    """

    def __init__(self, chunks: Sequence[Chunk], *, k1: float = 1.5, b: float = 0.75) -> None:
        self._chunks = list(chunks)
        self._k1 = k1
        self._b = b
        self._postings: dict[str, dict[int, int]] = defaultdict(dict)
        self._lengths: list[int] = []
        for index, chunk in enumerate(self._chunks):
            words = tokenize(chunk.searchable_text)
            self._lengths.append(len(words))
            for word, count in Counter(words).items():
                self._postings[word][index] = count
        self._average_length = sum(self._lengths) / max(1, len(self._lengths))

    def search(self, query: SearchQuery) -> list[SearchHit]:
        with stage(Technique.KEYWORDS) as this:
            hits = self._search(query)
            this.note(f"{len(hits)} matches", words=tokenize(query.text), results=table(hits))
            return hits

    def _search(self, query: SearchQuery) -> list[SearchHit]:
        scores: dict[int, float] = defaultdict(float)
        for word in set(tokenize(query.text)):
            postings = self._postings.get(word, {})
            rarity = self._rarity(len(postings))
            for index, count in postings.items():
                scores[index] += rarity * self._saturation(count, self._lengths[index])
        hits = [
            SearchHit(self._chunks[index], score)
            for index, score in scores.items()
            if query.allows(self._chunks[index])
        ]
        return sorted(hits, key=lambda hit: (-hit.score, hit.chunk.id))[: query.limit]

    def _rarity(self, matches: int) -> float:
        return math.log(1 + (len(self._chunks) - matches + 0.5) / (matches + 0.5))

    def _saturation(self, count: int, length: int) -> float:
        length_penalty = 1 - self._b + self._b * length / self._average_length
        return count * (self._k1 + 1) / (count + self._k1 * length_penalty)
