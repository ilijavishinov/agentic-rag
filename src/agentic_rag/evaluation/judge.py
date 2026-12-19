"""An optional metric that asks the model to grade the answer."""

from __future__ import annotations

import dspy

from agentic_rag.evaluation.cases import Case
from agentic_rag.evaluation.metrics import Assessment, Metric
from agentic_rag.steps import Step, StepSettings


class GradeSignature(dspy.Signature):  # type: ignore[misc]
    """Grade an answer against the reference answer.

    Judge only whether the facts agree. Ignore style, length and [n] markers. Correct extra
    details do no harm. A wrong fact is worse than a missing one."""

    question: str = dspy.InputField()
    reference: str = dspy.InputField()
    answer: str = dspy.InputField()
    explanation: str = dspy.OutputField(desc="One or two sentences")
    grade: int = dspy.OutputField(desc="0 wrong, 1 mostly wrong, 2 half, 3 mostly right, 4 right")


class GradeAnswer(Step):
    signature = GradeSignature

    def forward(self, question: str, reference: str, answer: str) -> Assessment:
        result = self.ask(question=question, reference=reference, answer=answer)
        return Assessment(min(max(result.grade, 0), 4) / 4, result.explanation)


class JudgeMetric(Metric):
    """Understands paraphrases that a word comparison misses. Costs one call per answer.

    A judge has its own errors, so check a sample of its grades by hand before you trust it.
    """

    def __init__(self, settings: StepSettings | None = None) -> None:
        self._grade = GradeAnswer(settings)

    def assess(self, case: Case, prediction: dspy.Prediction) -> Assessment:
        answer = getattr(prediction, "answer", "")
        if not answer:
            return Assessment(0.0, "There is no answer.")
        result: Assessment = self._grade(
            question=case.question, reference=case.answer, answer=answer
        )
        return result
