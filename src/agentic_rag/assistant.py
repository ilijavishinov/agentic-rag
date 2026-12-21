"""What an application talks to: ask a question, or watch the answer being written."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Sequence
from dataclasses import dataclass
from threading import Event as Signal
from typing import Any

import dspy
from dspy.streaming import StatusMessage, StatusMessageProvider, StreamListener, StreamResponse

from agentic_rag.domain import Answer, Turn
from agentic_rag.stopping import stop_requested, stopped_by
from agentic_rag.workflows import Workflow


@dataclass(frozen=True, slots=True)
class Progress:
    """The workflow started a new step."""

    message: str


@dataclass(frozen=True, slots=True)
class Token:
    """The next piece of the answer, exactly as the model writes it."""

    text: str


@dataclass(frozen=True, slots=True)
class Finished:
    """The complete answer. Its citations are checked, so show this text in the end."""

    answer: Answer


type Event = Progress | Token | Finished


class Assistant:
    """Wraps a workflow so that callers never see DSPy."""

    def __init__(self, workflow: Workflow) -> None:
        self._workflow = workflow
        self._runs: set[asyncio.Task[None]] = set()

    def ask(self, question: str, history: Sequence[Turn] = ()) -> Answer:
        return _to_answer(self._workflow(question=question, history=tuple(history)))

    async def stream(self, question: str, history: Sequence[Turn] = ()) -> AsyncGenerator[Event]:
        """Yield progress, then tokens, then the finished answer.

        Closing the stream early also ends the workflow, so no further model calls are made.
        """
        # DSPy's stream cannot be closed halfway: its thread would wait forever for a reader. So a
        # task of its own always reads it to the end, and `stop` makes that end come soon.
        stop = Signal()
        events: asyncio.Queue[Event | None] = asyncio.Queue()
        run = asyncio.create_task(self._run(events, stop, question, tuple(history)))
        self._runs.add(run)  # asyncio itself does not keep a task alive.
        run.add_done_callback(self._forget)
        try:
            while (event := await events.get()) is not None:
                yield event
            await run  # Raises the error of a workflow that failed.
        finally:
            stop.set()
            await asyncio.wait({run})

    async def _run(
        self,
        events: asyncio.Queue[Event | None],
        stop: Signal,
        question: str,
        history: tuple[Turn, ...],
    ) -> None:
        """Put every event of one run into the queue, and `None` at the end."""
        predictor = self._workflow.answer_predictor
        run = dspy.streamify(
            _StoppableRun(self._workflow, stop),
            status_message_provider=_StepMessages(),
            stream_listeners=[StreamListener("answer", predict=predictor)] if predictor else [],
        )
        try:
            async for item in run(question=question, history=history):
                match item:
                    case StatusMessage():
                        events.put_nowait(Progress(item.message))
                    case StreamResponse() if item.chunk:
                        events.put_nowait(Token(item.chunk))
                    case dspy.Prediction():
                        events.put_nowait(Finished(_to_answer(item)))
                    case _:
                        pass  # Raw model output of steps that nobody listens to.
        finally:
            events.put_nowait(None)

    def _forget(self, run: asyncio.Task[None]) -> None:
        self._runs.discard(run)
        if not run.cancelled():
            run.exception()  # Marks it as seen. After an early end, nobody else asks for it.


class _StoppableRun(dspy.Module):  # type: ignore[misc]
    """Sets the signal inside the thread that DSPy starts for the workflow."""

    def __init__(self, workflow: Workflow, stop: Signal) -> None:
        super().__init__()
        self.workflow = workflow
        self._stop = stop

    def forward(self, **inputs: Any) -> dspy.Prediction:
        with stopped_by(self._stop):
            return self.workflow(**inputs)


class _StepMessages(StatusMessageProvider):  # type: ignore[misc]
    """Asks each module to describe itself when it starts."""

    def module_start_status_message(self, instance: Any, inputs: dict[str, Any]) -> str | None:
        if stop_requested():
            return None  # Nobody reads it, and sending could wait forever.
        describe = getattr(instance, "describe", None)
        return describe(**inputs["kwargs"]) if describe else None

    def tool_start_status_message(self, instance: Any, inputs: dict[str, Any]) -> None:
        return None

    def tool_end_status_message(self, outputs: Any) -> None:
        return None


def _to_answer(prediction: dspy.Prediction) -> Answer:
    return Answer(
        text=prediction.answer,
        citations=prediction.citations,
        rejected_markers=prediction.rejected_markers,
        searches=prediction.searches,
    )
