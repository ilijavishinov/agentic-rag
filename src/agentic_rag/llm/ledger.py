"""Counting model calls and what they cost."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any

from dspy.utils.callback import BaseCallback

from agentic_rag.tracing import note_real_request


@dataclass(frozen=True, slots=True)
class CallRecord:
    """One request that really reached the model."""

    model: str
    seconds: float
    input_tokens: int
    output_tokens: int
    cost_usd: float


class CallLedger:
    """Collects a record per real request. Answers from DSPy's cache never show up here."""

    def __init__(self) -> None:
        self._records: list[CallRecord] = []
        self._lock = threading.Lock()

    def add(self, record: CallRecord) -> None:
        note_real_request(record.cost_usd)
        with self._lock:
            self._records.append(record)

    @property
    def records(self) -> tuple[CallRecord, ...]:
        with self._lock:
            return tuple(self._records)

    def summary(self) -> str:
        records = self.records
        tokens_in = sum(r.input_tokens for r in records)
        tokens_out = sum(r.output_tokens for r in records)
        cost = sum(r.cost_usd for r in records)
        return (
            f"{len(records)} model requests, {tokens_in:,} tokens in, "
            f"{tokens_out:,} tokens out, ${cost:.4f} at API list prices"
        )


class LMCallCounter(BaseCallback):  # type: ignore[misc]
    """Counts every LM call a program makes, including the ones served from cache.

    This measures what a workflow *needs*, so it stays the same on a repeated run.
    """

    def __init__(self) -> None:
        self.count = 0
        self._lock = threading.Lock()

    def on_lm_start(self, call_id: str, instance: Any, inputs: dict[str, Any]) -> None:
        with self._lock:
            self.count += 1
