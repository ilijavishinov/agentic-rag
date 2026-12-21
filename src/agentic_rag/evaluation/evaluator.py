"""Running the question set and summarizing the results."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from statistics import mean
from typing import Any

import dspy

from agentic_rag.domain import SearchHit
from agentic_rag.evaluation.cases import Case, Kind
from agentic_rag.evaluation.metrics import Metric, SourceRecallMetric, as_feedback, states
from agentic_rag.llm import LMCallCounter
from agentic_rag.reading import reading_as
from agentic_rag.retrieval import SearchQuery
from agentic_rag.text import normalize
from agentic_rag.tracing import Recorder, locate_loss, recording
from agentic_rag.workflows import Workflow


@dataclass(frozen=True, slots=True)
class Row:
    case: Case
    answer: str
    score: float
    feedback: str
    source_recall: float | None
    """`None` for questions that have no source."""
    lost_in: str = ""
    """The part of the pipeline that lost a missing fact. Empty if nothing is missing."""


@dataclass(frozen=True, slots=True)
class Report:
    rows: tuple[Row, ...]
    model_calls: int
    """Calls made by the workflow. Those of a judge are left out."""

    @property
    def score(self) -> float:
        return mean(row.score for row in self.rows)

    @property
    def calls_per_question(self) -> float:
        return self.model_calls / len(self.rows)

    def by_kind(self) -> dict[Kind, tuple[int, float, float | None]]:
        """Kind to (number of questions, answer score, source recall)."""
        table = {}
        for kind in Kind:
            rows = [row for row in self.rows if row.case.kind == kind]
            recalls = [row.source_recall for row in rows if row.source_recall is not None]
            if rows:
                score = mean(row.score for row in rows)
                table[kind] = (len(rows), score, mean(recalls) if recalls else None)
        return table


class Evaluator:
    """Answers every question and reports answer quality and search quality separately.

    A low answer score with a high source recall points at the writing step. A low source
    recall points at the search, and no better writing prompt will fix that.
    """

    def __init__(
        self,
        cases: Sequence[Case],
        metric: Metric,
        *,
        threads: int = 4,
        text_of: Callable[[str], str] | None = None,
    ) -> None:
        """`text_of` gives the text of a passage id. With it, rows say where a fact was lost."""
        if not cases:
            raise ValueError("There are no questions to evaluate")
        self._cases = list(cases)
        self._metric = metric
        self._threads = threads
        self._text_of = text_of

    def run(self, workflow: Workflow) -> Report:
        counter = LMCallCounter()
        callbacks = list(dspy.settings.callbacks)
        score = as_feedback(self._metric)

        def uncounted(*args: Any, **kwargs: Any) -> dspy.Prediction:
            # A judge calls the model too, but the workflow does not need those calls.
            with dspy.context(callbacks=callbacks):
                return score(*args, **kwargs)

        evaluate = dspy.Evaluate(
            devset=[case.to_example() for case in self._cases],
            metric=uncounted,
            num_threads=self._threads,
        )
        with dspy.context(callbacks=[*callbacks, counter]):
            result = evaluate(_Recorded(workflow))
        rows = [self._row(*entry) for entry in result.results]
        return Report(tuple(rows), model_calls=counter.count)

    def _row(
        self, example: dspy.Example, prediction: dspy.Prediction, score: dspy.Prediction | float
    ) -> Row:
        recall = SourceRecallMetric().assess(example.case, prediction)
        return Row(
            case=example.case,
            answer=getattr(prediction, "answer", ""),
            score=float(score),
            # DSPy passes a bare number instead of our metric's result if the workflow crashed.
            feedback=getattr(score, "feedback", "The workflow failed on this question."),
            source_recall=recall.score if recall else None,
            lost_in=self._lost_in(example.case, prediction),
        )

    def _lost_in(self, case: Case, prediction: dspy.Prediction) -> str:
        answer = normalize(getattr(prediction, "answer", "") or "")
        missing = [fact for fact in case.facts if not states(answer, fact)]
        stages = getattr(prediction, "stages", None)
        if not missing or stages is None or self._text_of is None:
            return ""
        return locate_loss(stages, lambda text: states(normalize(text), missing[0]), self._text_of)


class _Recorded(dspy.Module):  # type: ignore[misc]
    """Adds the stages of the run to the result of a workflow."""

    def __init__(self, workflow: Workflow) -> None:
        super().__init__()
        self.workflow = workflow

    def forward(self, **inputs: Any) -> dspy.Prediction:
        recorder = Recorder()
        with recording(recorder):
            prediction = self.workflow(**inputs)
        prediction.stages = recorder.stages()
        return prediction


@dataclass(frozen=True, slots=True)
class SearchReport:
    recall: float
    """The average share of needed documents among the results."""
    reciprocal_rank: float
    """1 if the first result is from a needed document, 1/2 if the second is, and so on."""
    facts: float
    """The average share of expected facts that the results state. Unlike `recall`, it notices the
    right document with the wrong passage."""


def evaluate_search(
    search: Callable[[SearchQuery], list[SearchHit]], cases: Sequence[Case], *, limit: int = 4
) -> dict[Kind, SearchReport]:
    """Score a search on the raw questions, without writing any answers.

    `search` is the `search` method of a retriever, or a `Search` that also reranks.
    """
    table = {}
    for kind in Kind:
        recalls, ranks, facts = [], [], []
        for case in cases:
            if case.kind != kind or not case.answerable:
                continue
            with reading_as(case.reader):
                hits = search(SearchQuery(case.question, limit=limit, reader=case.reader))
            text = normalize("\n".join(hit.chunk.text for hit in hits))
            facts.append(mean(states(text, fact) for fact in case.facts))
            found = [hit.chunk.document_id for hit in hits]
            needed = {option for source in case.sources for option in source.split("|")}
            recalls.append(1 - len(case.missing_sources(found)) / len(case.sources))
            ranks.append(
                next((1 / rank for rank, key in enumerate(found, 1) if key in needed), 0.0)
            )
        if recalls:
            table[kind] = SearchReport(mean(recalls), mean(ranks), mean(facts))
    return table
