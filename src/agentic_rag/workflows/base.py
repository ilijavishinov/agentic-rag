"""The interface of a workflow, and the part most workflows share.

`dspy.Module` brings its own metaclass, so these classes cannot also inherit from `ABC`.
Methods that a subclass must write raise `NotImplementedError` instead.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import dspy

from agentic_rag.domain import Reader, Turn
from agentic_rag.reading import reading_as
from agentic_rag.steps import (
    Evidence,
    ParsedQuestion,
    ParseQuestion,
    WriteAnswer,
    disagreement,
)
from agentic_rag.steps.evidence import resolve_citations
from agentic_rag.tracing import Technique, stage


@dataclass(frozen=True, slots=True)
class Draft:
    """An answer whose citations have not been checked yet."""

    text: str
    answered: bool
    disagreement: str = ""


class Workflow(dspy.Module):  # type: ignore[misc]
    """Question in, checked answer out.

    `forward` fixes the order: understand the question, run the workflow, check the citations.
    Subclasses only decide what happens in the middle. The returned prediction always has the
    same fields, so evaluation and optimization work for every workflow.
    """

    def __init__(self, parse_question: ParseQuestion, *, context_tokens: int = 1500) -> None:
        """`context_tokens` limits the passages in one prompt."""
        super().__init__()
        self.parse_question = parse_question
        self._context_tokens = context_tokens

    def forward(
        self, question: str, history: Sequence[Turn] = (), reader: Reader | None = None
    ) -> dspy.Prediction:
        """Without a `reader`, only public passages that count today are found."""
        with reading_as(reader or Reader()):
            parsed = self.parse_question(question=question, history=history)
            evidence = Evidence(self._context_tokens)
            draft = self.run(parsed, evidence)
        with stage(Technique.CITATIONS) as this:
            text, citations, rejected = resolve_citations(draft.text, evidence.chunks)
            this.note(
                f"{len(citations)} sources cited, {len(rejected)} invalid numbers removed",
                cited=[
                    {"number": c.marker, "id": c.chunk_id, "source": c.source} for c in citations
                ],
                removed=list(rejected),
            )
        return dspy.Prediction(
            answer=text,
            answered=draft.answered,
            disagreement=draft.disagreement,
            citations=citations,
            rejected_markers=rejected,
            passages=evidence.chunks,
            searches=evidence.searches,
        )

    def run(self, question: ParsedQuestion, evidence: Evidence) -> Draft:
        """Collect passages in `evidence` and write an answer from them."""
        raise NotImplementedError

    def load_state(self, state: dict[str, Any], **options: Any) -> None:
        """Prompts that were saved without Claude's reranker also fit a workflow that has it.

        The reranker is an option, so a file may not mention it. It then keeps its own prompt. Any
        other missing step is still an error, because the file is from a different workflow.
        """
        kept = {
            name: parameter.dump_state()
            for name, parameter in self.named_parameters()
            if "reranker" in name.split(".") and name not in state
        }
        super().load_state({**state, **kept}, **options)

    @property
    def calls_per_question(self) -> tuple[int, int]:
        """The fewest and the most model calls, without a reranker and without repeated requests.

        For telling somebody what a run may cost before it starts.
        """
        raise NotImplementedError

    @property
    def answer_predictor(self) -> Any | None:
        """The predictor whose `answer` field can be streamed to the user, if there is one."""
        return None


class EvidenceWorkflow(Workflow):
    """A workflow that first gathers all passages and then writes the answer once."""

    def __init__(
        self,
        parse_question: ParseQuestion,
        write_answer: WriteAnswer,
        *,
        context_tokens: int = 1500,
    ) -> None:
        super().__init__(parse_question, context_tokens=context_tokens)
        self.write_answer = write_answer

    def run(self, question: ParsedQuestion, evidence: Evidence) -> Draft:
        self.gather(question, evidence)
        result = self.write_answer(question=question.text, passages=evidence.for_answer())
        return Draft(result.answer, result.answered, disagreement(result))

    def gather(self, question: ParsedQuestion, evidence: Evidence) -> None:
        """Fill `evidence` with the passages the answer needs."""
        raise NotImplementedError

    @property
    def answer_predictor(self) -> Any:
        return self.write_answer.predict
