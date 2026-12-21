"""Multi-hop retrieval: each search builds on what the last one found."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from agentic_rag.retrieval import SearchQuery
from agentic_rag.steps import (
    CheckEvidence,
    Evidence,
    ParsedQuestion,
    ParseQuestion,
    PlanSearches,
    Search,
    WriteAnswer,
)
from agentic_rag.workflows.base import EvidenceWorkflow


class MultiHopWorkflow(EvidenceWorkflow):
    """Plan, search, check, and plan again until the evidence is enough.

    The code controls the loop and the model only makes the two decisions inside it. That
    limits the cost and makes every hop easy to inspect. Compare `AgentWorkflow`, where the
    model controls the loop.
    """

    def __init__(
        self,
        parse_question: ParseQuestion,
        plan_searches: PlanSearches,
        search: Search,
        check_evidence: CheckEvidence,
        write_answer: WriteAnswer,
        titles: Callable[[], Sequence[str]],
        *,
        max_hops: int = 3,
        context_tokens: int = 1500,
    ) -> None:
        """`titles` is asked again for each question, because it depends on the reader."""
        super().__init__(parse_question, write_answer, context_tokens=context_tokens)
        if max_hops < 1:
            raise ValueError("max_hops must be at least 1")
        self.plan_searches = plan_searches
        self.search = search
        self.check_evidence = check_evidence
        self._titles = titles
        self._max_hops = max_hops

    @property
    def calls_per_question(self) -> tuple[int, int]:
        # Parse and answer, and per hop a plan and a check. The last hop has no check.
        return 4, 1 + 2 * self._max_hops

    def gather(self, question: ParsedQuestion, evidence: Evidence) -> None:
        missing = "\n".join(question.parts)
        for hop in range(1, self._max_hops + 1):
            searches = self.plan_searches(
                question=question.text,
                titles=self._titles(),
                passages=evidence.render(),
                missing=missing,
                previous_searches=evidence.searches,
            )
            if not searches:
                return  # Nothing new to try, so another round would change nothing.
            for planned in searches:
                query = SearchQuery(
                    planned.query,
                    limit=self.search.limit,
                    required_terms=tuple(planned.required_words),
                )
                evidence.add(planned.query, self.search(query=query))
            if hop == self._max_hops:
                return  # The verdict could not trigger another hop, so save the call.
            verdict = self.check_evidence(question=question.text, passages=evidence.render())
            if verdict.enough:
                return
            missing = verdict.missing
