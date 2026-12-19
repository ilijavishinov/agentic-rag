"""The two decisions of a multi-hop search: what to look for next, and when to stop."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import dspy
from pydantic import BaseModel, Field

from agentic_rag.steps.base import Step


class PlannedSearch(BaseModel):
    """One search the model wants to run."""

    query: str = Field(description="A short search text about one thing")
    required_words: list[str] = Field(
        default_factory=list,
        description="Words every result must contain. Only for names or codes, else empty",
    )


class PlanSearchesSignature(dspy.Signature):  # type: ignore[misc]
    """Decide which searches to run next to answer the question.

    Answers are often spread over several documents: one passage names a role, an object or a
    place, and another document describes it. Use what the passages already say to make the
    next search specific. Choose topics that the document titles suggest exist. Do not repeat
    a search that was already run."""

    question: str = dspy.InputField()
    document_titles: list[str] = dspy.InputField(desc="Everything that can be searched")
    passages: str = dspy.InputField(desc="What was found so far")
    missing: str = dspy.InputField(desc="What is still unknown")
    previous_searches: list[str] = dspy.InputField()
    searches: list[PlannedSearch] = dspy.OutputField(desc="One or two searches")


class PlanSearches(Step):
    """Plans the next hop. From the second hop on, this is where the plan is revised."""

    signature = PlanSearchesSignature

    def __init__(self, *args: Any, max_searches: int = 2) -> None:
        super().__init__(*args)
        self._max_searches = max_searches

    def forward(
        self,
        question: str,
        titles: Sequence[str],
        passages: str,
        missing: str,
        previous_searches: Sequence[str],
    ) -> list[PlannedSearch]:
        result = self.ask(
            question=question,
            document_titles=list(titles),
            passages=passages,
            missing=missing,
            previous_searches=list(previous_searches),
        )
        done = {search.casefold() for search in previous_searches}
        fresh = [s for s in result.searches if s.query.strip() and s.query.casefold() not in done]
        return fresh[: self._max_searches]


@dataclass(frozen=True, slots=True)
class EvidenceVerdict:
    enough: bool
    missing: str


class CheckEvidenceSignature(dspy.Signature):  # type: ignore[misc]
    """Judge whether the passages contain everything needed to answer the question.

    Every fact in the answer must be stated in a passage. If the question asks for a name and
    the passages only give a role, the name is still missing."""

    question: str = dspy.InputField()
    passages: str = dspy.InputField()
    enough: bool = dspy.OutputField()
    missing: str = dspy.OutputField(desc="The fact to look for next. Empty when enough is true")


class CheckEvidence(Step):
    signature = CheckEvidenceSignature
    reason_first = True

    def forward(self, question: str, passages: str) -> EvidenceVerdict:
        result = self.ask(question=question, passages=passages)
        return EvidenceVerdict(enough=result.enough, missing=result.missing or "")

    def describe(self, **inputs: Any) -> str:
        return "Checking whether the passages are enough"
