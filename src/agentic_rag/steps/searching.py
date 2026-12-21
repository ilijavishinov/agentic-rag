"""Running a search, with an optional second look by a reranker."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Protocol

import dspy

from agentic_rag.domain import SearchHit
from agentic_rag.retrieval import Retriever, SearchQuery
from agentic_rag.steps.base import Step

logger = logging.getLogger(__name__)


class Reranker(Protocol):
    def __call__(self, question: str, hits: Sequence[SearchHit]) -> list[int]:
        """Positions in `hits`, most useful first. Positions may be left out."""
        ...


class RerankSignature(dspy.Signature):  # type: ignore[misc]
    """Order the candidate passages by how much they help to answer the question.

    Leave out passages that do not help at all."""

    question: str = dspy.InputField()
    candidates: str = dspy.InputField(desc="Numbered passages")
    ranking: list[int] = dspy.OutputField(desc="Candidate numbers, most helpful first")


class RerankPassages(Step):
    """A reranker that asks the language model. `CrossEncoderReranker` is the local one."""

    signature = RerankSignature

    def forward(self, question: str, hits: Sequence[SearchHit]) -> list[int]:
        candidates = "\n\n".join(
            f"[{number}] {hit.chunk.source}\n{hit.chunk.text}"
            for number, hit in enumerate(hits, start=1)
        )
        ranking = self.ask(question=question, candidates=candidates).ranking
        return [number - 1 for number in ranking]


class Search(dspy.Module):  # type: ignore[misc]
    """Retrieves passages and, if a reranker is given, improves their order.

    The reranker is an attribute of this module and not hidden inside a retriever. That way
    optimizers can find its prompt. When reranking fails, the original order is used, because an
    answer from slightly worse passages is better than none. With `strict`, the error is raised:
    an evaluation of the reranker must not score the original order by mistake.
    """

    def __init__(
        self,
        retriever: Retriever,
        reranker: Reranker | None = None,
        *,
        limit: int = 4,
        candidates: int = 12,
        strict: bool = False,
    ) -> None:
        super().__init__()
        self.retriever = retriever
        self.reranker = reranker
        self.limit = limit
        self._candidates = candidates
        self._strict = strict

    def forward(self, query: SearchQuery) -> list[SearchHit]:
        if self.reranker is None:
            return self.retriever.search(query)
        hits = self.retriever.search(query.with_limit(max(query.limit, self._candidates)))
        if len(hits) > 1:
            hits = self._reorder(query.text, hits)
        return hits[: query.limit]

    def _reorder(self, question: str, hits: list[SearchHit]) -> list[SearchHit]:
        assert self.reranker is not None
        try:
            ranking = self.reranker(question, hits)
        except Exception:
            if self._strict:
                raise
            logger.warning("Reranking failed, keeping the original order", exc_info=True)
            return hits
        chosen = [position for position in dict.fromkeys(ranking) if 0 <= position < len(hits)]
        # Candidates the reranker did not mention keep their order at the end.
        rest = [position for position in range(len(hits)) if position not in chosen]
        return [hits[position] for position in (*chosen, *rest)]

    def describe(self, query: SearchQuery) -> str:
        return f"Searching: {query.text}"
