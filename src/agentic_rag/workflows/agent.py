"""A ReAct agent that uses RAG as a tool."""

from __future__ import annotations

from collections.abc import Callable, Sequence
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
    disagreement,
)
from agentic_rag.tracing import Technique, stage
from agentic_rag.workflows.base import Draft, Workflow


class AgentSignature(dspy.Signature):  # type: ignore[misc]
    """Answer the question by looking things up. Never answer from memory.

    Ask about one fact at a time. When a lookup returns a role, a place or a thing instead of
    the final fact, ask about that next. Copy the [n] markers of the facts you use into your
    answer without changing them. If the documents do not contain the answer, say so and
    submit `answered` as false. If a lookup reports a contradiction, pass on both sides with
    their dates."""

    question: str = dspy.InputField()
    document_titles: list[str] = dspy.InputField(desc="Everything that can be looked up")
    answer: str = dspy.OutputField(desc="Brief, with the [n] markers from the lookups")
    answered: bool = dspy.OutputField(desc="False if the documents do not contain the answer")


@dataclass(frozen=True, slots=True)
class LookUpResult:
    answer: str
    disagreement: str


class LookUp(dspy.Module):  # type: ignore[misc]
    """One pass of RAG, small enough to be a tool.

    The agent gets a short cited answer instead of raw passages, so its context stays small
    however many lookups it makes. The passages themselves go into the shared evidence.
    """

    def __init__(self, search: Search, write_answer: WriteAnswer) -> None:
        super().__init__()
        self.search = search
        self.write_answer = write_answer

    def forward(self, question: str, evidence: Evidence) -> LookUpResult:
        hits = self.search(query=SearchQuery(question, limit=self.search.limit))
        numbers = evidence.add(question, hits)
        result = self.write_answer(question=question, passages=evidence.for_answer(numbers))
        return LookUpResult(str(result.answer), disagreement(result))


@dataclass(frozen=True, slots=True)
class _Run:
    look_up: LookUp
    evidence: Evidence
    disagreements: list[str]


# The model writes the tool's arguments, so the state of the current run has to reach the tool
# another way. A context variable also keeps parallel runs apart. The tool must not hold a
# reference to its workflow: optimizers copy workflows, and the tool of a copy would then
# still use the prompts of the original.
_current_run: ContextVar[_Run] = ContextVar("current_run")


def look_up(question: str) -> str:
    """Look one fact up in the documents. Returns a short answer with [n] markers."""
    run = _current_run.get()
    with stage(Technique.LOOK_UP, question) as this:
        result = run.look_up(question=question, evidence=run.evidence)
        this.note(result.answer)
    if result.disagreement:
        run.disagreements.append(result.disagreement)
    return str(result.answer)


class AgentWorkflow(Workflow):
    """The model decides how often to look something up and when it is done."""

    def __init__(
        self,
        parse_question: ParseQuestion,
        search: Search,
        write_answer: WriteAnswer,
        titles: Callable[[], Sequence[str]],
        settings: StepSettings | None = None,
        *,
        max_turns: int = 6,
        context_tokens: int = 1500,
    ) -> None:
        super().__init__(parse_question, context_tokens=context_tokens)
        self.look_up = LookUp(search, write_answer)
        self._titles = titles
        self._settings = settings or StepSettings()
        self._max_turns = max_turns
        self.agent = dspy.ReAct(AgentSignature, tools=[look_up], max_iters=max_turns)

    @property
    def calls_per_question(self) -> tuple[int, int]:
        # Parse, then per turn a thought and maybe a lookup, and sometimes a last summary.
        return 3, 2 + 2 * self._max_turns

    def run(self, question: ParsedQuestion, evidence: Evidence) -> Draft:
        run = _Run(self.look_up, evidence, [])
        token = _current_run.set(run)
        try:
            with self._settings.active(), stage(Technique.AGENT, question.text) as this:
                titles = list(self._titles())
                result = self.agent(question=question.text, document_titles=titles)
                this.note(f"Finished after {len(evidence.searches)} lookups")
        finally:
            _current_run.reset(token)
        return Draft(result.answer or "", bool(result.answered), " ".join(run.disagreements))
