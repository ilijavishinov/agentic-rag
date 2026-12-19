"""Writing the answer."""

from __future__ import annotations

from typing import Any

import dspy

from agentic_rag.steps.base import Step


class WriteAnswerSignature(dspy.Signature):  # type: ignore[misc]
    """Answer the question using only the numbered passages.

    Put the number of the supporting passage in square brackets after each fact, like [2].
    Be brief and give exact names and numbers. If the passages do not contain the answer, say
    so in one sentence and set `answered` to false. Do not guess."""

    question: str = dspy.InputField()
    passages: str = dspy.InputField()
    answer: str = dspy.OutputField()
    answered: bool = dspy.OutputField(desc="False if the passages do not contain the answer")


class WriteAnswer(Step):
    signature = WriteAnswerSignature

    def forward(self, question: str, passages: str) -> dspy.Prediction:
        return self.ask(question=question, passages=passages)

    def describe(self, **inputs: Any) -> str:
        return "Writing the answer"
