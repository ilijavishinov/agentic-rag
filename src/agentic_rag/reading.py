"""Who is asking, for every search of the current run.

Several places start searches, and one that forgot the reader would leak a restricted passage. So
the workflow sets the reader once, and `Search` adds it to every query. Without a reader, only
public passages are found.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from agentic_rag.domain import Reader

_reader: ContextVar[Reader | None] = ContextVar("reader", default=None)


@contextmanager
def reading_as(reader: Reader) -> Iterator[None]:
    """Every search inside this block sees only what `reader` may see."""
    token = _reader.set(reader)
    try:
        yield
    finally:
        _reader.reset(token)


def current_reader() -> Reader:
    return _reader.get() or Reader()
