"""Writing down what happens while a question is answered.

Code reports with `stage(...)` and does not care who listens. Without a recorder, that costs almost
nothing. With one, every stage is kept, and a listener can follow live.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

from agentic_rag.domain import SearchHit
from agentic_rag.tracing.techniques import Technique


@dataclass(slots=True)
class Stage:
    """One thing that happened. It is filled in while it runs."""

    technique: Technique
    title: str = ""
    """What it works on, known at the start: "Searching for ..."."""
    id: int = 0
    parent: int | None = None
    summary: str = ""
    """What came out of it, in one line."""
    details: dict[str, Any] = field(default_factory=dict)
    state: str = "running"
    started: float = 0.0
    """Seconds since the question arrived."""
    seconds: float = 0.0

    def note(self, summary: str = "", **details: Any) -> None:
        """Add results. Only values that can be written as JSON."""
        self.summary = summary or self.summary
        self.details.update(details)

    def to_json(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "parent": self.parent,
            "technique": self.technique.name.lower(),
            "group": self.technique.group,
            "label": self.technique.label,
            "explanation": self.technique.explanation,
            "title": self.title,
            "summary": self.summary,
            "details": self.details,
            "state": self.state,
            "started": round(self.started, 3),
            "seconds": round(self.seconds, 3),
        }


type Listener = Callable[[dict[str, Any]], None]


class Recorder:
    """The stages of one question. The listener hears about each one twice: start and end."""

    def __init__(self, listener: Listener | None = None) -> None:
        self._listener = listener
        self._stages: list[Stage] = []
        self._lock = threading.Lock()
        self._zero = time.perf_counter()

    def stages(self) -> list[dict[str, Any]]:
        with self._lock:
            return [stage.to_json() for stage in self._stages]

    def begin(self, stage: Stage) -> None:
        parent = _current.get()
        with self._lock:
            stage.id = len(self._stages) + 1
            stage.parent = parent.id if parent else None
            stage.started = time.perf_counter() - self._zero
            self._stages.append(stage)
        self._tell(stage)

    def end(self, stage: Stage, error: BaseException | None = None) -> None:
        stage.seconds = time.perf_counter() - self._zero - stage.started
        stage.state = "failed" if error else "done"
        if error:
            stage.note(f"{type(error).__name__}: {error}")
        self._tell(stage)

    def _tell(self, stage: Stage) -> None:
        if self._listener is not None:
            self._listener(stage.to_json())


_recorder: ContextVar[Recorder | None] = ContextVar("recorder", default=None)
_current: ContextVar[Stage | None] = ContextVar("current_stage", default=None)


@contextmanager
def recording(recorder: Recorder) -> Iterator[None]:
    """Everything inside this block reports to `recorder`."""
    recorders, stages = _recorder.set(recorder), _current.set(None)
    try:
        yield
    finally:
        _current.reset(stages)
        _recorder.reset(recorders)


@contextmanager
def stage(technique: Technique, title: str = "") -> Iterator[Stage]:
    """Report one stage. Stages that start inside the block belong to it."""
    this = Stage(technique, title)
    recorder = _recorder.get()
    if recorder is None:
        yield this
        return
    recorder.begin(this)
    token = _current.set(this)
    try:
        yield this
    except BaseException as error:
        recorder.end(this, error)
        raise
    else:
        recorder.end(this)
    finally:
        _current.reset(token)


def note(summary: str = "", **details: Any) -> None:
    """Add to the stage that is running now, for code that did not open it."""
    if this := _current.get():
        this.note(summary, **details)


def current_recorder() -> Recorder | None:
    return _recorder.get()


def table(hits: Sequence[SearchHit], limit: int = 12) -> list[dict[str, Any]]:
    """The first results as rows, for the details of a stage."""
    return [
        {"id": hit.chunk.id, "source": hit.chunk.source, "score": round(hit.score, 4)}
        for hit in hits[:limit]
    ]
