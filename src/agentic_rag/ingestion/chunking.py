"""Splitting documents along their own structure."""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from typing import Protocol

from agentic_rag.domain import Chunk, Document
from agentic_rag.text import count_tokens

_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")


class Chunker(Protocol):
    @property
    def version(self) -> str:
        """Changes whenever the same document would be split differently."""
        ...

    def split(self, document: Document) -> list[Chunk]: ...


class HeadingChunker:
    """One chunk per section, or several when a section is too long.

    A chunk never crosses a heading, never cuts a sentence and never cuts a table. A single
    table or sentence above the limit stays whole, because half a table is worse than a
    slightly large chunk.
    """

    def __init__(self, max_tokens: int = 200) -> None:
        if max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        self._max_tokens = max_tokens

    @property
    def version(self) -> str:
        return f"heading-{self._max_tokens}"

    def split(self, document: Document) -> list[Chunk]:
        texts = [
            (section, text)
            for section, body in _sections(document.text)
            for text in self._pack(self._units(body))
        ]
        return [
            Chunk(
                id=f"{document.id}#{number}",
                document_id=document.id,
                title=document.title,
                section=section,
                text=text,
                access=document.access,
                valid_from=document.valid_from,
                valid_until=document.valid_until,
            )
            for number, (section, text) in enumerate(texts)
        ]

    def _units(self, body: str) -> Iterator[str]:
        """The smallest pieces that may be separated: paragraphs, tables, or sentences."""
        for block in re.split(r"\n\s*\n", body.strip()):
            is_table = block.lstrip().startswith("|")
            if is_table or count_tokens(block) <= self._max_tokens:
                yield block
            else:
                yield from _SENTENCE_END.split(block)

    def _pack(self, units: Iterable[str]) -> Iterator[str]:
        """Join neighbouring units until the next one would no longer fit."""
        current = ""
        for unit in units:
            joined = f"{current}\n\n{unit}" if current else unit
            if current and count_tokens(joined) > self._max_tokens:
                yield current
                current = unit
            else:
                current = joined
        if current:
            yield current


def _sections(text: str) -> Iterator[tuple[str, str]]:
    """Yield (heading path, body) for every section that has text.

    The level-one heading is the document title, so it is left out of the path.
    """
    path: list[tuple[int, str]] = []
    body: list[str] = []

    for line in [*text.splitlines(), None]:
        heading = _HEADING.match(line) if line is not None else None
        if line is not None and heading is None:
            body.append(line)
            continue
        if any(part.strip() for part in body):
            yield " > ".join(name for _, name in path), "\n".join(body)
        body = []
        if heading:
            level = len(heading[1])
            path = [(depth, name) for depth, name in path if depth < level]
            if level > 1:
                path.append((level, heading[2].strip()))
