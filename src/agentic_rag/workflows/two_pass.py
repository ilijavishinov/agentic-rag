"""Two-pass retrieval: find the right documents, then the right passages in them."""

from __future__ import annotations

from agentic_rag.retrieval import ReciprocalRankFusion, SearchQuery
from agentic_rag.steps import (
    Evidence,
    ParsedQuestion,
    ParseQuestion,
    PickDocuments,
    Search,
    WriteAnswer,
)
from agentic_rag.workflows.base import EvidenceWorkflow


class TwoPassWorkflow(EvidenceWorkflow):
    """Searches broadly, lets the model pick documents, then searches only inside those.

    The first pass is good at finding topics, the second at finding details. Both results
    are merged, so a wrong pick cannot lose what the first pass already found.
    """

    def __init__(
        self,
        parse_question: ParseQuestion,
        search: Search,
        pick_documents: PickDocuments,
        write_answer: WriteAnswer,
        fusion: ReciprocalRankFusion | None = None,
        *,
        first_pass_limit: int = 12,
        context_tokens: int = 1500,
    ) -> None:
        super().__init__(parse_question, write_answer, context_tokens=context_tokens)
        self.search = search
        self.pick_documents = pick_documents
        self._fusion = fusion or ReciprocalRankFusion()
        self._first_pass_limit = first_pass_limit

    @property
    def calls_per_question(self) -> tuple[int, int]:
        return 3, 3  # Parse, pick and answer.

    def gather(self, question: ParsedQuestion, evidence: Evidence) -> None:
        for part in question.parts:
            broad = self.search(query=SearchQuery(part, limit=self._first_pass_limit))
            chosen = self.pick_documents(question=part, hits=broad) if broad else []
            if chosen:
                inside = SearchQuery(
                    part, limit=self._first_pass_limit, document_ids=frozenset(chosen)
                )
                # The second pass was aimed at chosen documents, so it counts double.
                broad = self._fusion.fuse([(1.0, broad), (2.0, self.search(query=inside))])
            evidence.add(part, broad[: self.search.limit + len(chosen)])
