"""Running the question set and summarizing the results."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from statistics import mean
from threading import Event, Lock
from typing import Any

import dspy

from agentic_rag.domain import SearchHit
from agentic_rag.evaluation.cases import Case, Kind
from agentic_rag.evaluation.metrics import (
    CitationMetric,
    FactMetric,
    Metric,
    SourceRecallMetric,
    as_feedback,
    states,
)
from agentic_rag.llm import LMCallCounter
from agentic_rag.reading import reading_as
from agentic_rag.retrieval import SearchQuery
from agentic_rag.stopping import stopped_by
from agentic_rag.text import normalize
from agentic_rag.tracing import ModelCallTracer, Recorder, locate_loss, recording
from agentic_rag.workflows import Workflow


@dataclass(frozen=True, slots=True)
class Row:
    case: Case
    answer: str
    score: float
    feedback: str
    source_recall: float | None
    """`None` for questions that have no source."""
    facts: float = 0.0
    """The part of the score for saying the right things."""
    citations: float | None = None
    """The part of the score for citing the right pages. `None` as for `source_recall`."""
    lost_in: str = ""
    """The part of the pipeline that lost a missing fact. Empty if nothing is missing."""
    stages: tuple[dict[str, Any], ...] = ()
    """Every step on the way to the answer, as in a trace."""
    failed: bool = False

    def to_json(self) -> dict[str, Any]:
        """Plain values, for a page or a file."""
        calls = [s["details"] for s in self.stages if s["technique"] == "model_call"]
        return {
            "id": self.case.id,
            "kind": self.case.kind.value,
            "question": self.case.question,
            "history": [turn.question for turn in self.case.history],
            "reader": ", ".join(self.case.roles) or "everyone",
            "on": self.case.on.isoformat(),
            "expected": self.case.answer,
            "answer": self.answer,
            "score": self.score,
            "facts": self.facts,
            "citations": self.citations,
            "source_recall": self.source_recall,
            "feedback": self.feedback,
            "lost_in": self.lost_in,
            "failed": self.failed,
            "calls": len(calls),
            "saved_calls": sum(call.get("saved_reply", False) for call in calls),
            "stages": list(self.stages),
        }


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


class EvaluationStoppedError(RuntimeError):
    """Raised when nobody waits for the report any more. Part of a report would mislead."""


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

    def run(
        self,
        workflow: Workflow,
        *,
        on_row: Callable[[Row], None] | None = None,
        stop: Event | None = None,
    ) -> Report:
        """`on_row` hears about each question once, as soon as it is scored, from any thread.

        Setting `stop` ends the run before the next model call.
        """
        stop = stop or Event()
        rows: dict[str, Row] = {}
        lock = Lock()

        def announce(row: Row) -> None:
            with lock:  # DSPy runs a slow question a second time. The first result counts.
                if row.case.id in rows:
                    return
                rows[row.case.id] = row
            if on_row is not None and not stop.is_set():
                on_row(row)

        counter = LMCallCounter()
        callbacks = list(dspy.settings.callbacks)
        score = as_feedback(self._metric)

        def uncounted(example: dspy.Example, prediction: dspy.Prediction, *rest: Any) -> Any:
            # A judge calls the model too, but the workflow does not need those calls.
            with dspy.context(callbacks=callbacks):
                result = score(example, prediction, *rest)
            announce(self._row(example.case, prediction, result))
            return result

        def failed(case: Case, error: Exception, stages: list[dict[str, Any]]) -> None:
            announce(_failed_row(case, f"The workflow failed on this question: {error}", stages))

        inputs = ("question", "history", "reader", "case")
        evaluate = dspy.Evaluate(
            devset=[case.to_example().with_inputs(*inputs) for case in self._cases],
            metric=uncounted,
            num_threads=self._threads,
        )
        try:
            with dspy.context(callbacks=[*callbacks, counter]):
                evaluate(_Observed(workflow, stop, failed))
        except Exception as error:
            if stop.is_set():
                raise EvaluationStoppedError("The evaluation was stopped") from error
            raise
        if stop.is_set():
            raise EvaluationStoppedError("The evaluation was stopped")
        complete = [
            rows.get(case.id) or _failed_row(case, "This question could not be scored.")
            for case in self._cases
        ]
        return Report(tuple(complete), model_calls=counter.count)

    def _row(self, case: Case, prediction: dspy.Prediction, score: dspy.Prediction) -> Row:
        recall = SourceRecallMetric().assess(case, prediction)
        citations = CitationMetric().assess(case, prediction)
        return Row(
            case=case,
            answer=prediction.answer,
            score=float(score),
            feedback=score.feedback,
            source_recall=recall.score if recall else None,
            facts=FactMetric().assess(case, prediction).score,
            citations=citations.score if citations else None,
            lost_in=self._lost_in(case, prediction),
            stages=tuple(prediction.stages),
        )

    def _lost_in(self, case: Case, prediction: dspy.Prediction) -> str:
        answer = normalize(prediction.answer or "")
        missing = [fact for fact in case.facts if not states(answer, fact)]
        if not missing or self._text_of is None:
            return ""
        return locate_loss(
            prediction.stages, lambda text: states(normalize(text), missing[0]), self._text_of
        )


def _failed_row(case: Case, reason: str, stages: Sequence[dict[str, Any]] = ()) -> Row:
    return Row(
        case=case,
        answer="",
        score=0.0,
        feedback=reason,
        source_recall=0.0 if case.answerable else None,
        citations=0.0 if case.answerable else None,
        stages=tuple(stages),
        failed=True,
    )


class _Observed(dspy.Module):  # type: ignore[misc]
    """Adds the stages of the run to the result of a workflow, and lets it be stopped."""

    def __init__(
        self,
        workflow: Workflow,
        stop: Event,
        on_failure: Callable[[Case, Exception, list[dict[str, Any]]], None],
    ) -> None:
        super().__init__()
        self.workflow = workflow
        self._stop = stop
        self._on_failure = on_failure

    def forward(self, case: Case, **inputs: Any) -> dspy.Prediction:
        recorder = Recorder()
        callbacks = [*dspy.settings.callbacks, ModelCallTracer()]
        try:
            with (
                stopped_by(self._stop),
                recording(recorder),
                dspy.context(callbacks=callbacks),
            ):
                prediction = self.workflow(**inputs)
        except Exception as error:
            self._on_failure(case, error, recorder.stages())
            raise
        prediction.stages = recorder.stages()
        return prediction


@dataclass(frozen=True, slots=True)
class SearchReport:
    questions: int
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
            table[kind] = SearchReport(len(recalls), mean(recalls), mean(ranks), mean(facts))
    return table
