"""Running a search, with an optional second look by a reranker."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import replace
from typing import Protocol

import dspy

from agentic_rag.domain import SearchHit
from agentic_rag.reading import current_reader
from agentic_rag.retrieval import Corpus, Retriever, SearchQuery, without_copies
from agentic_rag.steps.base import Step
from agentic_rag.steps.passages import passage, quoted
from agentic_rag.tracing import Technique, stage, table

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
        candidates = quoted(passage(number, hit.chunk) for number, hit in enumerate(hits, start=1))
        ranking = self.ask(question=question, candidates=candidates).ranking
        return [number - 1 for number in ranking]


class Search(dspy.Module):  # type: ignore[misc]
    """One query, from the index to the passages that go to the model.

        filter by reader and date, find, drop copies, rerank, widen to whole sections, cut

    The filter is part of the query, so hidden passages are never even candidates. Every search of
    every workflow goes through here, and nothing else adds the reader.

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
        corpus: Corpus | None = None,
        limit: int = 4,
        candidates: int = 12,
        strict: bool = False,
    ) -> None:
        """With a `corpus`, small pieces are widened to the section they come from."""
        super().__init__()
        self.retriever = retriever
        self.reranker = reranker
        self.limit = limit
        self._corpus = corpus
        self._candidates = candidates
        self._strict = strict

    def forward(self, query: SearchQuery) -> list[SearchHit]:
        query = replace(query, reader=current_reader())
        with stage(Technique.SEARCH, query.text) as this:
            self._report_filter(query)
            # Copies, split sections and reranking all need more candidates than results.
            wide = query.with_limit(max(query.limit, self._candidates))
            candidates = self._without_copies(self.retriever.search(wide))
            ranked = self._reorder(query.text, candidates) if len(candidates) > 1 else candidates
            hits = self._whole_sections(ranked, query.limit)
            this.note(
                f"{len(hits)} passages",
                required_words=list(query.required_terms),
                only_in=sorted(query.document_ids or ()),
                candidates=[hit.chunk.id for hit in candidates],
                results=table(hits),
            )
            return hits

    def _report_filter(self, query: SearchQuery) -> None:
        if self._corpus is None:
            return
        reader = query.reader
        with stage(Technique.VISIBILITY) as this:
            restricted, outdated = self._corpus.hidden_from(reader)
            total = len(self._corpus)
            this.note(
                f"{total - restricted - outdated} of {total} passages are searched",
                need_another_role=restricted,
                not_valid_on_this_day=outdated,
                roles=sorted(reader.roles),
                day=reader.day.isoformat(),
            )

    @staticmethod
    def _without_copies(hits: list[SearchHit]) -> list[SearchHit]:
        kept, dropped = without_copies(hits)
        if dropped:
            with stage(Technique.COPIES) as this:
                this.note(f"{len(dropped)} dropped", dropped=table(dropped))
        return kept

    def _reorder(self, question: str, hits: list[SearchHit]) -> list[SearchHit]:
        if self.reranker is None:
            return hits
        with stage(Technique.RERANKING) as this:
            try:
                ranking = self.reranker(question, hits)
            except Exception:
                if self._strict:
                    raise
                logger.warning("Reranking failed, keeping the original order", exc_info=True)
                this.note("Failed, so the original order stays")
                return hits
            chosen = [position for position in dict.fromkeys(ranking) if 0 <= position < len(hits)]
            # Candidates the reranker did not mention keep their order at the end.
            rest = [position for position in range(len(hits)) if position not in chosen]
            order = [*chosen, *rest]
            reranked = [hits[position] for position in order]
            moved = sum(position != place for place, position in enumerate(order))
            this.note(
                f"{moved} of {len(hits)} candidates moved",
                reranker=type(self.reranker).__name__,
                before=table(hits),
                after=table(reranked),
            )
            return reranked

    def _whole_sections(self, hits: list[SearchHit], limit: int) -> list[SearchHit]:
        if self._corpus is None:
            return hits[:limit]
        wholes: dict[str, SearchHit] = {}
        for hit in hits:
            whole = self._corpus.whole_section(hit.chunk)
            wholes.setdefault(whole.id, SearchHit(whole, hit.score))
        result = list(wholes.values())[:limit]
        found = {hit.chunk.id for hit in hits}
        if widened := [hit for hit in result if hit.chunk.id not in found]:
            with stage(Technique.WHOLE_SECTIONS) as this:
                this.note(
                    f"{len(widened)} of {len(result)} passages widened to their section",
                    widened=table(widened),
                )
        return result

    def describe(self, query: SearchQuery) -> str:
        return f"Searching: {query.text}"
