"""Evaluations for a page: what can be run, one live run at a time, and the reports so far."""

from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
from dataclasses import asdict
from threading import Event
from typing import Any

from agentic_rag.domain import SearchHit
from agentic_rag.evaluation.cases import Case, Part, select_cases
from agentic_rag.evaluation.evaluator import Evaluator, Report, Row, evaluate_search
from agentic_rag.evaluation.metrics import Metric
from agentic_rag.evaluation.store import EvaluationPlan, EvaluationStore
from agentic_rag.retrieval import SearchQuery
from agentic_rag.workflows import Workflow


class EvaluationBusyError(RuntimeError):
    """Raised when a second run is started. Two at once would only slow each other down."""


class EvaluationService:
    def __init__(
        self,
        cases: Sequence[Case],
        workflows: Mapping[str, Workflow],
        metric: Callable[[bool], Metric],
        store: EvaluationStore,
        *,
        search: Callable[[SearchQuery], list[SearchHit]] | None = None,
        text_of: Callable[[str], str] | None = None,
        setup: str = "",
    ) -> None:
        """`metric` builds the scoring, with a judge or without.

        `search` is scored whenever the page opens, so leave it out if it calls a model. The page
        then also says that searches cost something.
        """
        self._cases = list(cases)
        self._workflows = workflows
        self._metric = metric
        self._store = store
        self._search = search
        self._text_of = text_of
        self._setup = setup
        self._running: asyncio.Task[Report] | None = None

    def overview(self) -> dict[str, Any]:
        """Everything a page needs to offer a run and to list the earlier ones."""
        return {
            "setup": self._setup,
            "workflows": [
                {"name": name, "calls": list(workflow.calls_per_question)}
                for name, workflow in self._workflows.items()
            ],
            "groups": {
                part.value: Counter(case.kind.value for case in select_cases(self._cases, part))
                for part in Part
            },
            "can_search": self._search is not None,
            "reports": self._store.recent(),
        }

    def report(self, report_id: str) -> dict[str, Any] | None:
        return self._store.get(report_id)

    def search_scores(self, limit: int) -> list[dict[str, Any]]:
        """The search alone, for each kind of question. Calls no model."""
        if self._search is None:
            return []
        table = evaluate_search(self._search, self._cases, limit=limit)
        return [{"kind": kind.value} | asdict(report) for kind, report in table.items()]

    def check(self, plan: EvaluationPlan) -> None:
        """Say what is wrong with a plan before anything starts."""
        if self._running is not None and not self._running.done():
            raise EvaluationBusyError("Another evaluation is still running")
        if plan.workflow not in self._workflows:
            raise ValueError(f"Unknown workflow {plan.workflow!r}")
        if not select_cases(self._cases, plan.part, plan.kind):
            raise ValueError(f"There are no {plan.kind} questions in the {plan.part} group")

    async def run(self, plan: EvaluationPlan) -> AsyncGenerator[dict[str, Any]]:
        """Yield each question as soon as it is scored, then the id of the finished report.

        Closing the stream early stops the run and keeps nothing. Replies that Claude already gave
        are in DSPy's cache, so the next try continues from there at no cost.
        """
        self.check(plan)
        cases = select_cases(self._cases, plan.part, plan.kind)
        evaluator = Evaluator(cases, self._metric(plan.judge), text_of=self._text_of)
        stop = Event()
        events: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def tell(row: Row) -> None:
            loop.call_soon_threadsafe(events.put_nowait, {"type": "row", "row": row.to_json()})

        def work() -> Report:
            try:
                return evaluator.run(self._workflows[plan.workflow], on_row=tell, stop=stop)
            finally:
                loop.call_soon_threadsafe(events.put_nowait, None)

        # Kept here, because a run that was left goes on until its current model calls end.
        self._running = run = asyncio.create_task(asyncio.to_thread(work))
        run.add_done_callback(_look_at_error)
        try:
            yield {"type": "started", "questions": len(cases)}
            while (event := await events.get()) is not None:
                yield event
            report = await run
            yield {"type": "finished", "id": self._store.save(plan, report, setup=self._setup)}
        finally:
            stop.set()
            await asyncio.wait({run})


def _look_at_error(run: asyncio.Task[Report]) -> None:
    """Otherwise asyncio complains about the error of a run that nobody waited for."""
    if not run.cancelled():
        run.exception()
