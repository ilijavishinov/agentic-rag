"""Understanding the question before searching."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import dspy

from agentic_rag.domain import Turn
from agentic_rag.steps.base import Step
from agentic_rag.tracing import Technique, stage


@dataclass(frozen=True, slots=True)
class ParsedQuestion:
    text: str
    """The question in a form that can be understood without the conversation."""
    parts: tuple[str, ...]
    """The independent questions inside it. At least one."""


class ParseQuestionSignature(dspy.Signature):  # type: ignore[misc]
    """Prepare a user's question for a document search.

    Replace words like "it" or "that person" with what they refer to in the conversation.
    Then list the separate questions it contains. Keep a question whole when its second half
    depends on the answer to the first. Never answer, and never add details."""

    conversation: str = dspy.InputField(desc="Earlier turns, oldest first. May be empty.")
    question: str = dspy.InputField()
    standalone_question: str = dspy.OutputField(desc="Clear without the conversation")
    separate_questions: list[str] = dspy.OutputField(desc="Usually one, at most four")


class ParseQuestion(Step):
    """Resolves follow-up questions and splits compound ones."""

    signature = ParseQuestionSignature

    def __init__(self, *args: Any, max_parts: int = 4, max_turns: int = 5) -> None:
        super().__init__(*args)
        self._max_parts = max_parts
        self._max_turns = max_turns

    def forward(self, question: str, history: Sequence[Turn] = ()) -> ParsedQuestion:
        conversation = "\n".join(
            f"User: {turn.question}\nAssistant: {turn.answer}"
            for turn in history[-self._max_turns :]
        )
        with stage(Technique.REWRITING, question) as this:
            result = self.ask(conversation=conversation or "(none)", question=question)
            text = result.standalone_question.strip() or question
            parts = [part.strip() for part in result.separate_questions or [] if part.strip()]
            parsed = ParsedQuestion(text=text, parts=tuple(parts[: self._max_parts]) or (text,))
            this.note(
                "Unchanged" if parsed.parts == (question,) else " / ".join(parsed.parts),
                original=question,
                rewritten=text,
                parts=list(parsed.parts),
                earlier_turns=min(len(history), self._max_turns),
            )
            return parsed

    def describe(self, **inputs: Any) -> str:
        return "Reading the question"
