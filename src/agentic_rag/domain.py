"""The vocabulary that every other package shares. Nothing here knows about DSPy."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class Document:
    """A source file before it is split."""

    id: str
    title: str
    text: str


@dataclass(frozen=True, slots=True)
class Chunk:
    """The unit of search: a piece of one section of one document."""

    id: str
    document_id: str
    title: str
    section: str
    text: str

    @property
    def source(self) -> str:
        """Where the text comes from, for prompts and citations."""
        return f"{self.title} > {self.section}" if self.section else self.title

    @property
    def searchable_text(self) -> str:
        """The text that gets indexed. Headings often hold the best keywords."""
        return f"{self.source}\n{self.text}"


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
