"""Writing the answer."""

from __future__ import annotations

from typing import Any

import dspy

from agentic_rag.steps.base import Step
from agentic_rag.tracing import Technique, stage


class WriteAnswerSignature(dspy.Signature):  # type: ignore[misc]
    """Answer the question using only the numbered passages.

    Put the number of the supporting passage in square brackets after each fact, like [2].
    Be brief and give exact names and numbers. If the passages do not contain the answer, say
    so in one sentence and set `answered` to false. Do not guess.

    If two passages contradict each other about something the answer needs, do not pick one. Give
    both statements, each with its number and the date since which it is valid."""

    question: str = dspy.InputField()
    passages: str = dspy.InputField()
    answer: str = dspy.OutputField()
    answered: bool = dspy.OutputField(desc="False if the passages do not contain the answer")
    disagreement: str = dspy.OutputField(
        desc="One sentence on what the passages contradict each other about, or the word none"
    )


class WriteAnswer(Step):
    signature = WriteAnswerSignature

    def forward(self, question: str, passages: str) -> dspy.Prediction:
        with stage(Technique.WRITING) as this:
            result = self.ask(question=question, passages=passages)
            this.note("Answered" if result.answered else "The passages do not contain the answer")
            if disagreement(result):
                this.note("The sources disagree", disagreement=disagreement(result))
            return result

    def describe(self, **inputs: Any) -> str:
        return "Writing the answer"


def disagreement(result: dspy.Prediction) -> str:
    """The contradiction in words, or nothing.

    The model is asked for the word "none", because DSPy rejects a reply without the field, and an
    empty field is easily forgotten.
    """
    text = str(getattr(result, "disagreement", "") or "").strip()
    return "" if text.strip(" .()").lower() in {"", "none", "n/a", "empty", "no"} else text
