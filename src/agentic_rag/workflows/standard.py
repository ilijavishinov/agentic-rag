"""Standard RAG: search once, then answer."""

from __future__ import annotations

from agentic_rag.retrieval import SearchQuery
from agentic_rag.steps import Evidence, ParsedQuestion, ParseQuestion, Search, WriteAnswer
from agentic_rag.workflows.base import EvidenceWorkflow


class StandardWorkflow(EvidenceWorkflow):
    """One search per part of the question. Cheap, and enough for most questions."""

    def __init__(
        self,
        parse_question: ParseQuestion,
        search: Search,
        write_answer: WriteAnswer,
        *,
        context_tokens: int = 1500,
    ) -> None:
        super().__init__(parse_question, write_answer, context_tokens=context_tokens)
        self.search = search

    @property
    def calls_per_question(self) -> tuple[int, int]:
        return 2, 2  # Parse and answer.

    def gather(self, question: ParsedQuestion, evidence: Evidence) -> None:
        for part in question.parts:
            evidence.add(part, self.search(query=SearchQuery(part, limit=self.search.limit)))
