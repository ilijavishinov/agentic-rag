"""Numbered passages, and the check that every citation points to one of them."""

from __future__ import annotations

import re
from collections.abc import Iterable

from agentic_rag.domain import Chunk, Citation, SearchHit

_MARKER = re.compile(r"\s*\[(\d+(?:\s*,\s*\d+)*)\]")


class Evidence:
    """The passages collected for one question.

    A chunk keeps its number however often it is found again, so a citation written early
    in a long run still means the same passage at the end.
    """

    def __init__(self) -> None:
        self._numbers: dict[str, int] = {}
        self._chunks: list[Chunk] = []
        self._searches: list[str] = []

    def add(self, search: str, hits: Iterable[SearchHit]) -> list[int]:
        """Record a search and its hits. Returns the numbers of the hits."""
        self._searches.append(search)
        numbers = []
        for hit in hits:
            if hit.chunk.id not in self._numbers:
                self._chunks.append(hit.chunk)
                self._numbers[hit.chunk.id] = len(self._chunks)
            numbers.append(self._numbers[hit.chunk.id])
        return numbers

    @property
    def chunks(self) -> tuple[Chunk, ...]:
        return tuple(self._chunks)

    @property
    def searches(self) -> tuple[str, ...]:
        return tuple(self._searches)

    def render(self, numbers: Iterable[int] | None = None) -> str:
        """The passages as prompt text: all of them, or only the given numbers."""
        wanted = range(1, len(self._chunks) + 1) if numbers is None else numbers
        passages = [
            f"[{number}] {self._chunks[number - 1].source}\n{self._chunks[number - 1].text}"
            for number in wanted
        ]
        return "\n\n".join(passages) or "(no passages found)"


def resolve_citations(
    text: str, chunks: tuple[Chunk, ...]
) -> tuple[str, tuple[Citation, ...], tuple[int, ...]]:
    """Check the `[n]` markers in `text` against the passages that were really retrieved.

    Returns the text without invalid markers, the valid citations, and the rejected numbers.
    This proves that a source exists, not that it supports the sentence. The metrics look
    at that second question.
    """
    cited: dict[int, Citation] = {}
    rejected: list[int] = []

    def check(match: re.Match[str]) -> str:
        valid = []
        for number in map(int, match[1].split(",")):
            if 1 <= number <= len(chunks):
                chunk = chunks[number - 1]
                cited[number] = Citation(number, chunk.id, chunk.document_id, chunk.source)
                valid.append(number)
            else:
                rejected.append(number)
        space = match[0][: len(match[0]) - len(match[0].lstrip())]
        return space + "".join(f"[{number}]" for number in valid) if valid else ""

    cleaned = _MARKER.sub(check, text).strip()
    citations = tuple(cited[number] for number in sorted(cited))
    return cleaned, citations, tuple(dict.fromkeys(rejected))
