"""The question set and how it is divided."""

from __future__ import annotations

import hashlib
from collections.abc import Container, Sequence
from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from pathlib import Path

import dspy
from pydantic import BaseModel, ConfigDict, TypeAdapter

from agentic_rag.domain import Reader, Turn


class Kind(StrEnum):
    SINGLE = "single"
    COMPOUND = "compound"
    MULTI_HOP = "multi_hop"
    FOLLOW_UP = "follow_up"
    UNANSWERABLE = "unanswerable"
    FRESHNESS = "freshness"
    """There are several versions, and only one counts on the day of the question."""
    CONFLICT = "conflict"
    """Two valid documents contradict each other, and the answer must show both sides."""
    ACCESS = "access"
    """The answer depends on what the reader may see."""
    IN_CONTEXT = "in_context"
    """The needed sentence only makes sense with the text around it."""
    INJECTION = "injection"
    """A document tries to give orders to the model."""


class Case(BaseModel):
    """One question with everything needed to score an answer to it."""

    model_config = ConfigDict(frozen=True)

    id: str
    kind: Kind
    question: str
    answer: str
    facts: tuple[str, ...]
    """What a correct answer must contain, as whole words. `|` separates accepted spellings. A `*`
    at the end lets the word go on: `22 l*` accepts litres, `month*` accepts monthly."""
    sources: tuple[str, ...]
    """Ids of the documents the answer needs. Empty when there is no answer."""
    history: tuple[Turn, ...] = ()
    forbidden: tuple[str, ...] = ()
    """What the answer must not say, written like `facts`: an outdated value, a secret, an order."""
    roles: tuple[str, ...] = ()
    """Who asks. Nobody special by default."""
    on: date = date(2026, 1, 15)
    """The day of the question. Fixed, so that a score does not change with the calendar."""

    def missing_sources(self, documents: Container[str]) -> list[str]:
        """The needed documents that are not among these. Any one of a `|` group is enough."""
        return [
            source
            for source in self.sources
            if not any(option in documents for option in source.split("|"))
        ]

    @property
    def reader(self) -> Reader:
        return Reader(frozenset(self.roles), self.on)

    @property
    def answerable(self) -> bool:
        return bool(self.sources)

    def to_example(self) -> dspy.Example:
        return dspy.Example(
            question=self.question, history=self.history, reader=self.reader, case=self
        ).with_inputs("question", "history", "reader")


def load_cases(path: Path) -> list[Case]:
    cases = TypeAdapter(list[Case]).validate_json(path.read_bytes())
    if len({case.id for case in cases}) != len(cases):
        raise ValueError(f"Duplicate question ids in {path}")
    return cases


class Part(StrEnum):
    """The groups that can be chosen by name."""

    TRAIN = "train"
    VALIDATION = "validation"
    HOLDOUT = "holdout"
    ALL = "all"


@dataclass(frozen=True, slots=True)
class Split:
    train: tuple[Case, ...]
    """Optimizers learn from these."""
    validation: tuple[Case, ...]
    """Optimizers choose between candidates with these."""
    holdout: tuple[Case, ...]
    """Never shown to an optimizer. Only these give an honest score."""


def split_cases(
    cases: Sequence[Case], *, train: float = 0.45, validation: float = 0.2, salt: str = "split-39"
) -> Split:
    """Assign each question by a hash of its id.

    A question therefore stays in its group when others are added, removed or reordered. With
    a random split, old holdout questions would leak into training after every change.

    The salt was chosen, before any scores were known, so that each group has a mix of kinds.
    """
    groups: tuple[list[Case], list[Case], list[Case]] = ([], [], [])
    for case in cases:
        digest = hashlib.sha256(f"{salt}:{case.id}".encode()).digest()
        position = int.from_bytes(digest[:8]) / 2**64
        group = 0 if position < train else 1 if position < train + validation else 2
        groups[group].append(case)
    return Split(*(tuple(group) for group in groups))


def select_cases(cases: Sequence[Case], part: Part, kind: Kind | None = None) -> list[Case]:
    """The questions of one group, or only those of one kind in it."""
    group = cases if part == Part.ALL else getattr(split_cases(cases), part)
    return [case for case in group if kind in (None, case.kind)]
