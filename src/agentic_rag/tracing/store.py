"""Keeping traces and the opinions about them, as files that a person can read."""

from __future__ import annotations

import logging
import secrets
from collections.abc import Iterator
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta
from itertools import islice, takewhile
from pathlib import Path
from typing import Any

from agentic_rag.records import RecordFolder

logger = logging.getLogger(__name__)

STOPPED = "Stopped, because nobody was waiting for the answer any more"
"""The error of a run that ended because the reader left. Not a problem of the answer."""


@dataclass(frozen=True, slots=True)
class Trace:
    """One question from start to end."""

    id: str
    asked_at: datetime
    workflow: str
    question: str
    answer: str
    answered: bool
    stages: list[dict[str, Any]]
    error: str = ""
    reader: str = ""
    helpful: bool | None = None
    """What the user thought. `None` if they did not say."""
    comment: str = ""


def new_trace_id() -> str:
    return secrets.token_hex(4)


class TraceStore:
    """One readable file per question, for example `2026-01-15_14-03-59_461aa35b.json`.

    A trace holds questions, answers and whole prompts, also from restricted documents. The folder
    is as confidential as the most confidential document.
    """

    def __init__(self, folder: Path) -> None:
        self._files = RecordFolder(folder)

    def save(self, trace: Trace) -> None:
        record = asdict(trace) | {"asked_at": trace.asked_at.isoformat()}
        record["stages"] = record.pop("stages")  # The long part comes last in the file.
        self._files.write(trace.id, trace.asked_at, record)

    def rate(self, trace_id: str, helpful: bool, comment: str = "") -> bool:
        """Returns `False` if there is no such trace. A second opinion replaces the first."""
        trace = self.get(trace_id)
        if trace is None:
            return False
        self.save(replace(trace, helpful=helpful, comment=comment))
        return True

    def get(self, trace_id: str) -> Trace | None:
        path = self._files.find(trace_id)
        record = self._files.read(path) if path else None
        return _to_trace(record) if record else None

    def path(self, trace_id: str) -> Path | None:
        """The file of a trace, to open it in an editor."""
        return self._files.find(trace_id)

    def recent(self, limit: int = 20) -> list[Trace]:
        return list(islice(self._all(), limit))

    def since(self, days: int) -> list[Trace]:
        """Oldest first."""
        start = datetime.now() - timedelta(days=days)
        return list(takewhile(lambda trace: trace.asked_at >= start, self._all()))[::-1]

    def _all(self) -> Iterator[Trace]:
        """Newest first, without files that somebody changed into something else."""
        traces = (_to_trace(record) for _, record in self._files.newest())
        return (trace for trace in traces if trace is not None)


def _to_trace(record: dict[str, Any]) -> Trace | None:
    try:
        fields: dict[str, Any] = {
            **record,
            "asked_at": datetime.fromisoformat(record["asked_at"]),
        }
        return Trace(**fields)
    except (KeyError, TypeError, ValueError):
        logger.warning("Skipping the trace %s, its file is incomplete", record.get("id"))
        return None
