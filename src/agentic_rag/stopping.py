"""Ending a run that nobody is waiting for any more.

A streamed workflow runs in a thread of its own, and Python cannot stop a thread from the
outside. So the run carries a signal, and the engine looks at it before and during each model
call. Without it, closing the web page would leave the remaining calls running.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from threading import Event

_signal: ContextVar[Event | None] = ContextVar("stop_signal", default=None)


@contextmanager
def stopped_by(signal: Event) -> Iterator[None]:
    """Everything that runs inside this block stops once `signal` is set."""
    token = _signal.set(signal)
    try:
        yield
    finally:
        _signal.reset(token)


def stop_requested() -> bool:
    signal = _signal.get()
    return signal is not None and signal.is_set()
