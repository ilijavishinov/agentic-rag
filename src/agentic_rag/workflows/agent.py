"""A ReAct agent that uses RAG as a tool."""

from __future__ import annotations

from collections.abc import Sequence
from contextvars import ContextVar
from dataclasses import dataclass

import dspy

from agentic_rag.retrieval import SearchQuery
from agentic_rag.steps import (
    Evidence,
    ParsedQuestion,
    ParseQuestion,
    Search,
    StepSettings,
    WriteAnswer,
)
from agentic_rag.workflows.base import Draft, Workflow


class AgentSignature(dspy.Signature):  # type: ignore[misc]
    """Answer the question by looking things up. Never answer from memory.

    Ask about one fact at a time. When a lookup returns a role, a place or a thing instead of
    the final fact, ask about that next. Copy the [n] markers of the facts you use into your
    answer without changing them. If the documents do not contain the answer, say so and
    submit `answered` as false."""

    question: str = dspy.InputField()
    document_titles: list[str] = dspy.InputField(desc="Everything that can be looked up")
    answer: str = dspy.OutputField(desc="Brief, with the [n] markers from the lookups")
    answered: bool = dspy.OutputField(desc="False if the documents do not contain the answer")


class LookUp(dspy.Module):  # type: ignore[misc]
    """One pass of RAG, small enough to be a tool.

    The agent gets a short cited answer instead of raw passages, so its context stays small
    however many lookups it makes. The passages themselves go into the shared evidence.
    """

    def __init__(self, search: Search, write_answer: WriteAnswer) -> None:
        super().__init__()
        self.search = search
        self.write_answer = write_answer

    def forward(self, question: str, evidence: Evidence) -> str:
        hits = self.search(query=SearchQuery(question, limit=self.search.limit))
        numbers = evidence.add(question, hits)
        result = self.write_answer(question=question, passages=evidence.render(numbers))
        return str(result.answer)


@dataclass(frozen=True, slots=True)
class _Run:
    look_up: LookUp
    evidence: Evidence


# The model writes the tool's arguments, so the state of the current run has to reach the tool
# another way. A context variable also keeps parallel runs apart. The tool must not hold a
# reference to its workflow: optimizers copy workflows, and the tool of a copy would then
# still use the prompts of the original.
_current_run: ContextVar[_Run] = ContextVar("current_run")


def look_up(question: str) -> str:
    """Look one fact up in the documents. Returns a short answer with [n] markers."""
    run = _current_run.get()
    return str(run.look_up(question=question, evidence=run.evidence))


class AgentWorkflow(Workflow):
    """The model decides how often to look something up and when it is done."""

    def __init__(
        self,
        parse_question: ParseQuestion,
        search: Search,
        write_answer: WriteAnswer,
        titles: Sequence[str],
        settings: StepSettings | None = None,
        *,
        max_turns: int = 6,
    ) -> None:
        super().__init__(parse_question)
        self.look_up = LookUp(search, write_answer)
        self._titles = list(titles)
        self._settings = settings or StepSettings()
        self.agent = dspy.ReAct(AgentSignature, tools=[look_up], max_iters=max_turns)

    def run(self, question: ParsedQuestion, evidence: Evidence) -> Draft:
        token = _current_run.set(_Run(self.look_up, evidence))
        try:
            with self._settings.active():
                result = self.agent(question=question.text, document_titles=self._titles)
        finally:
            _current_run.reset(token)
        return Draft(text=result.answer or "", answered=bool(result.answered))
