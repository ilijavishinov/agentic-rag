"""The vocabulary that every other package shares. Nothing here knows about DSPy."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Any, Self


@dataclass(frozen=True, slots=True)
class Document:
    """A source file before it is split."""

    id: str
    title: str
    text: str
    access: tuple[str, ...] = ()
    """Roles that may read it. Empty means everyone."""
    valid_from: date | None = None
    valid_until: date | None = None
    """The first day on which it no longer counts, because a newer version has replaced it."""
    replaces: str = ""
    """Id of the older version, if there is one."""


@dataclass(frozen=True, slots=True)
class Reader:
    """Who is asking, and for which day. Decides which passages exist for a question.

    The default has no roles, so whoever forgets to set it sees less and never more.
    """

    roles: frozenset[str] = frozenset()
    on: date | None = None
    """Answer with the rules of this day. `None` means today."""

    @property
    def day(self) -> date:
        return self.on or date.today()


@dataclass(frozen=True, slots=True)
class Chunk:
    """The unit of search: a piece of one section of one document."""

    id: str
    document_id: str
    title: str
    section: str
    text: str
    context: str = ""
    """One line, written by a model, that says what the piece is about. Only used for searching:
    a citation must point to the document's own words."""
    access: tuple[str, ...] = ()
    valid_from: date | None = None
    valid_until: date | None = None

    @property
    def source(self) -> str:
        """Where the text comes from, for prompts and citations."""
        return f"{self.title} > {self.section}" if self.section else self.title

    @property
    def searchable_text(self) -> str:
        """The text that gets indexed. Headings and context often hold the best keywords."""
        return "\n".join(part for part in (self.source, self.context, self.text) if part)

    def may_be_read_by(self, reader: Reader) -> bool:
        return not self.access or not reader.roles.isdisjoint(self.access)

    def is_valid_on(self, day: date) -> bool:
        started = self.valid_from is None or self.valid_from <= day
        return started and (self.valid_until is None or day < self.valid_until)

    def to_row(self) -> dict[str, Any]:
        """Plain values, for a database or a file."""
        days = {name: _iso(getattr(self, name)) for name in ("valid_from", "valid_until")}
        return asdict(self) | days | {"access": list(self.access)}

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> Self:
        days = {name: _day(row.get(name)) for name in ("valid_from", "valid_until")}
        return cls(**{**row, **days, "access": tuple(row.get("access") or ())})


@dataclass(frozen=True, slots=True)
class SearchHit:
    """A chunk that was found. Scores only compare within one result list."""

    chunk: Chunk
    score: float


@dataclass(frozen=True, slots=True)
class Fact:
    """How one thing relates to another, as stated in one chunk. The edges of the graph."""

    chunk_id: str
    subject: str
    relation: str
    object: str


@dataclass(frozen=True, slots=True)
class Turn:
    """One earlier question and its answer."""

    question: str
    answer: str


@dataclass(frozen=True, slots=True)
class Citation:
    """A `[n]` marker in an answer, resolved to the chunk it points to."""

    marker: int
    chunk_id: str
    document_id: str
    source: str


@dataclass(frozen=True, slots=True)
class Answer:
    """What the application returns for a question."""

    text: str
    citations: tuple[Citation, ...] = ()
    rejected_markers: tuple[int, ...] = ()
    """Markers the model wrote that match no retrieved passage. They are removed from `text`."""
    searches: tuple[str, ...] = field(default=())
    disagreement: str = ""
    """What the sources contradict each other about. Empty when they agree."""
    answered: bool = True
    """False when the documents do not contain the answer."""


def _iso(day: date | None) -> str:
    return day.isoformat() if day else ""


def _day(text: str | None) -> date | None:
    return date.fromisoformat(text) if text else None
