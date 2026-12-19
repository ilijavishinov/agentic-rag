"""What an application talks to: ask a question, or watch the answer being written."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import Any

import dspy
from dspy.streaming import StatusMessage, StatusMessageProvider, StreamListener, StreamResponse

from agentic_rag.domain import Answer, Turn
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

    def ask(self, question: str, history: Sequence[Turn] = ()) -> Answer:
        return _to_answer(self._workflow(question=question, history=tuple(history)))

    async def stream(self, question: str, history: Sequence[Turn] = ()) -> AsyncIterator[Event]:
        """Yield progress, then tokens, then the finished answer."""
        predictor = self._workflow.answer_predictor
        listeners = [StreamListener("answer", predict=predictor)] if predictor else []
        run = dspy.streamify(
            self._workflow,
            status_message_provider=_StepMessages(),
            stream_listeners=listeners,
        )
        async for item in run(question=question, history=tuple(history)):
            match item:
                case StatusMessage():
                    yield Progress(item.message)
                case StreamResponse() if item.chunk:
                    yield Token(item.chunk)
                case dspy.Prediction():
                    yield Finished(_to_answer(item))
                case _:
                    pass  # Raw model output of steps that nobody listens to.


class _StepMessages(StatusMessageProvider):  # type: ignore[misc]
    """Asks each module to describe itself when it starts."""

    def module_start_status_message(self, instance: Any, inputs: dict[str, Any]) -> str | None:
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
