"""What an application talks to: ask a question, or watch the answer being written."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from threading import Event as Signal
from typing import Any

import dspy
from dspy.streaming import StatusMessage, StatusMessageProvider, StreamListener, StreamResponse

from agentic_rag.domain import Answer, Reader, Turn
from agentic_rag.stopping import stop_requested, stopped_by
from agentic_rag.tracing import (
    STOPPED,
    ModelCallTracer,
    Recorder,
    Trace,
    TraceStore,
    new_trace_id,
    recording,
)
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
class StageChanged:
    """A stage started or ended. Comes twice for each, with the same `id`."""

    stage: dict[str, Any]


@dataclass(frozen=True, slots=True)
class Finished:
    """The complete answer. Its citations are checked, so show this text in the end."""

    answer: Answer
    trace_id: str = ""
    """What feedback has to refer to. Empty if traces are not kept."""


type Event = Progress | StageChanged | Token | Finished


class Assistant:
    """Wraps a workflow so that callers never see DSPy.

    With a trace store, every question leaves a trace, also one that failed.
    """

    def __init__(
        self, workflow: Workflow, traces: TraceStore | None = None, *, name: str = ""
    ) -> None:
        """`name` is how the workflow is called in the traces."""
        self._workflow = workflow
        self._traces = traces
        self._name = name
        self._runs: set[asyncio.Task[None]] = set()

    def ask(
        self, question: str, history: Sequence[Turn] = (), reader: Reader | None = None
    ) -> Answer:
        run = _ObservedRun(self._workflow, Signal(), Recorder())
        inputs = {"question": question, "history": tuple(history), "reader": reader or Reader()}
        with self._kept(run, inputs):
            return _to_answer(run(**inputs))

    async def stream(
        self, question: str, history: Sequence[Turn] = (), reader: Reader | None = None
    ) -> AsyncGenerator[Event]:
        """Yield progress and stages, then tokens, then the finished answer.

        Closing the stream early also ends the workflow, so no further model calls are made.
        """
        # DSPy's stream cannot be closed halfway: its thread would wait forever for a reader. So a
        # task of its own always reads it to the end, and `stop` makes that end come soon.
        stop = Signal()
        events: asyncio.Queue[Event | None] = asyncio.Queue()
        inputs = {"question": question, "history": tuple(history), "reader": reader or Reader()}
        run = asyncio.create_task(self._run(events, stop, inputs))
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
        inputs: dict[str, Any],
    ) -> None:
        """Put every event of one run into the queue, and `None` at the end."""
        loop = asyncio.get_running_loop()

        def tell(stage: dict[str, Any]) -> None:
            # The workflow runs in a thread of its own, and an asyncio queue is not made for that.
            if not stop.is_set():
                loop.call_soon_threadsafe(events.put_nowait, StageChanged(stage))

        observed = _ObservedRun(self._workflow, stop, Recorder(tell))
        predictor = self._workflow.answer_predictor
        run = dspy.streamify(
            observed,
            status_message_provider=_StepMessages(),
            stream_listeners=[StreamListener("answer", predict=predictor)] if predictor else [],
        )
        finished: Finished | None = None
        try:
            with self._kept(observed, inputs) as trace_id:
                async for item in run(**inputs):
                    match item:
                        case StatusMessage():
                            events.put_nowait(Progress(item.message))
                        case StreamResponse() if item.chunk:
                            events.put_nowait(Token(item.chunk))
                        case dspy.Prediction():
                            finished = Finished(_to_answer(item), trace_id)
                        case _:
                            pass  # Raw model output of steps that nobody listens to.
            if finished is not None:  # Now the trace is saved, so feedback can refer to it.
                events.put_nowait(finished)
        finally:
            events.put_nowait(None)

    @contextmanager
    def _kept(self, run: _ObservedRun, inputs: dict[str, Any]) -> Iterator[str]:
        """Save the trace of what happens in this block. Yields its id."""
        if self._traces is None:
            yield ""
            return
        trace_id, asked_at, error = new_trace_id(), datetime.now(), ""
        try:
            yield trace_id
        except BaseException as problem:
            error = STOPPED if run.stop.is_set() else str(problem) or type(problem).__name__
            raise
        finally:
            answer = _to_answer(run.prediction) if run.prediction else Answer("", answered=False)
            reader: Reader = inputs["reader"]
            self._traces.save(
                Trace(
                    id=trace_id,
                    asked_at=asked_at,
                    workflow=self._name,
                    question=inputs["question"],
                    answer=answer.text,
                    answered=answer.answered,
                    stages=run.recorder.stages(),
                    error=error,
                    reader=f"{', '.join(sorted(reader.roles)) or 'everyone'} on {reader.day}",
                )
            )

    def _forget(self, run: asyncio.Task[None]) -> None:
        self._runs.discard(run)
        if not run.cancelled():
            run.exception()  # Marks it as seen. After an early end, nobody else asks for it.


class _ObservedRun(dspy.Module):  # type: ignore[misc]
    """Sets the signal and the recorder inside the thread that DSPy starts for the workflow."""

    def __init__(self, workflow: Workflow, stop: Signal, recorder: Recorder) -> None:
        super().__init__()
        self.workflow = workflow
        self.recorder = recorder
        self.prediction: dspy.Prediction | None = None
        self.stop = stop

    def forward(self, **inputs: Any) -> dspy.Prediction:
        callbacks = [*dspy.settings.callbacks, ModelCallTracer()]
        with (
            stopped_by(self.stop),
            recording(self.recorder),
            dspy.context(callbacks=callbacks),
        ):
            self.prediction = self.workflow(**inputs)
        return self.prediction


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
        disagreement=prediction.disagreement,
        answered=prediction.answered,
    )
