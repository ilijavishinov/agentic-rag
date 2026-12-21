"""Reading traces: where an answer was lost, and what users were unhappy with."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

from agentic_rag.tracing.store import STOPPED, Trace


def locate_loss(
    stages: Sequence[dict[str, Any]],
    needed: Callable[[str], bool],
    text_of: Callable[[str], str],
) -> str:
    """The part of the pipeline that lost a fact which the answer should have had.

    `needed` says whether a text states the fact, `text_of` gives the text of a passage id.
    """

    def held(passages: Iterator[str]) -> bool:
        return any(needed(text_of(passage)) for passage in passages)

    searches = [stage["details"] for stage in stages if stage["technique"] == "search"]
    contexts = [stage["details"] for stage in stages if stage["technique"] == "context"]
    if not held(key for search in searches for key in search.get("candidates", ())):
        return "retrieval: no search found the passage"
    if not held(row["id"] for search in searches for row in search.get("results", ())):
        return "ranking: the passage was found but ranked too low"
    if not held(row["id"] for context in contexts for row in context.get("sent", ())):
        return "context: the passage did not fit into the prompt"
    return "generation: the model had the passage and did not use it"


@dataclass(frozen=True, slots=True)
class Gap:
    """A question that did not go well, and the best guess why."""

    trace: Trace
    reason: str


def find_gaps(traces: Sequence[Trace]) -> list[Gap]:
    """Everything a person should look at: complaints first, then questions without an answer."""
    gaps = [Gap(trace, _reason(trace)) for trace in traces if _needs_a_look(trace)]
    return sorted(gaps, key=lambda gap: gap.trace.helpful is not False)


def _needs_a_look(trace: Trace) -> bool:
    if trace.helpful is not None:
        return not trace.helpful
    return trace.error != STOPPED and (bool(trace.error) or not trace.answered)


def _reason(trace: Trace) -> str:
    """Without the right answer at hand, this can only say where to look first."""
    if trace.error:
        return f"The run failed: {trace.error}"
    sent = [
        row
        for stage in trace.stages
        if stage["technique"] == "context"
        for row in stage["details"].get("sent", ())
    ]
    if not sent:
        return "No passage was found. The documents do not cover it, or they use other words."
    if not trace.answered:
        return (
            "Passages were found, but none has the answer. Either the documents do not say it, or "
            "the search missed the right passage."
        )
    if not any(
        stage["technique"] == "citations" and stage["details"].get("cited")
        for stage in trace.stages
    ):
        return "The answer cites nothing. Look at what the model was given."
    return "Answered from passages. Check whether they are the right ones and still up to date."
