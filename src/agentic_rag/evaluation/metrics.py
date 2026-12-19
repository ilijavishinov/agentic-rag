"""Scoring an answer, with a reason in words.

The number is enough for Bootstrap and MIPROv2. GEPA also reads the words: they tell its
reflection model what went wrong, so write them like advice to a colleague.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import dspy

from agentic_rag.evaluation.cases import Case
from agentic_rag.text import normalize

_MARKER = re.compile(r"\[\d+\]")


@dataclass(frozen=True, slots=True)
class Assessment:
    score: float
    """From 0 (useless) to 1 (perfect)."""
    feedback: str


class Metric(ABC):
    @abstractmethod
    def assess(self, case: Case, prediction: dspy.Prediction) -> Assessment | None:
        """Score one prediction, or return `None` if this metric does not apply to the case."""


class FactMetric(Metric):
    """The share of expected facts that the answer states.

    For a question without an answer, the right behaviour is to say so.
    """

    def assess(self, case: Case, prediction: dspy.Prediction) -> Assessment:
        answered = bool(getattr(prediction, "answered", False))
        if not case.answerable:
            if answered:
                return Assessment(0.0, "The documents do not answer this, but an answer was given.")
            return Assessment(1.0, "Correctly said that the documents do not answer this.")
        if not answered:
            return Assessment(
                0.0, f"Gave up, but the documents do answer this. Expected: {case.answer}"
            )
        answer = normalize(_MARKER.sub("", prediction.answer))
        missing = [fact for fact in case.facts if not _states(answer, fact)]
        score = 1 - len(missing) / len(case.facts)
        if missing:
            return Assessment(score, f"Missing from the answer: {missing}. Expected: {case.answer}")
        return Assessment(score, "All expected facts are there.")


class CitationMetric(Metric):
    """The share of needed documents that the answer cites. Invented markers cost extra."""

    def assess(self, case: Case, prediction: dspy.Prediction) -> Assessment | None:
        if not case.answerable:
            return None
        cited = {citation.document_id for citation in getattr(prediction, "citations", ())}
        uncited = [source for source in case.sources if source not in cited]
        score = 1 - len(uncited) / len(case.sources)
        feedback = [f"Not cited: {uncited}."] if uncited else ["All needed sources are cited."]
        if invented := getattr(prediction, "rejected_markers", ()):
            score /= 2
            feedback.append(f"These markers match no passage: {list(invented)}.")
        return Assessment(score, " ".join(feedback))


class SourceRecallMetric(Metric):
    """The share of needed documents that the searches found, whatever the answer says.

    It counts documents, not passages: the right document with the wrong section still counts.
    """

    def assess(self, case: Case, prediction: dspy.Prediction) -> Assessment | None:
        if not case.answerable:
            return None
        found = {chunk.document_id for chunk in getattr(prediction, "passages", ())}
        missed = [source for source in case.sources if source not in found]
        score = 1 - len(missed) / len(case.sources)
        if not missed:
            return Assessment(score, "The searches found a passage from every needed document.")
        searches = list(getattr(prediction, "searches", ()))
        return Assessment(score, f"The searches {searches} never found {missed}.")


class CombinedMetric(Metric):
    """A weighted average of several metrics.

    A part with weight 0 does not change the score, but its feedback is still included.
    """

    def __init__(self, parts: Sequence[tuple[float, Metric]]) -> None:
        if sum(weight for weight, _ in parts) <= 0:
            raise ValueError("At least one metric needs a positive weight")
        self._parts = list(parts)

    def assess(self, case: Case, prediction: dspy.Prediction) -> Assessment | None:
        results = [(weight, metric.assess(case, prediction)) for weight, metric in self._parts]
        valid = [(weight, result) for weight, result in results if result is not None]
        total = sum(weight for weight, _ in valid)
        if total == 0:
            return None
        score = sum(weight * result.score for weight, result in valid) / total
        return Assessment(score, " ".join(result.feedback for _, result in valid))


def default_metric(judge: Metric | None = None) -> Metric:
    """Facts count most, then citations. Search problems are reported but not scored."""
    parts = [(0.7, FactMetric()), (0.3, CitationMetric()), (0.0, SourceRecallMetric())]
    return CombinedMetric([*parts, (0.5, judge)] if judge else parts)


def as_score(metric: Metric) -> Callable[..., float]:
    """The form that Bootstrap and MIPROv2 expect: a plain number."""

    def score(example: dspy.Example, prediction: dspy.Prediction, trace: Any = None) -> float:
        assessment = metric.assess(example.case, prediction)
        return assessment.score if assessment else 1.0

    return score


def as_feedback(metric: Metric) -> Callable[..., dspy.Prediction]:
    """The form that GEPA expects: a number and the reason for it."""

    def feedback(
        example: dspy.Example,
        prediction: dspy.Prediction,
        trace: Any = None,
        pred_name: str | None = None,
        pred_trace: Any = None,
    ) -> dspy.Prediction:
        assessment = metric.assess(example.case, prediction) or Assessment(1.0, "Not scored.")
        return dspy.Prediction(score=assessment.score, feedback=assessment.feedback)

    return feedback


def _states(answer: str, fact: str) -> bool:
    """True if the answer contains one of the spellings, not as part of a longer number."""
    return any(
        re.search(rf"(?<![\w.]){re.escape(normalize(spelling))}(?!\d)", answer)
        for spelling in fact.split("|")
    )
