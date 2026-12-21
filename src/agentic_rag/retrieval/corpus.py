"""The indexed passages as a whole: what a reader may see, and which pieces belong together."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from itertools import groupby

from agentic_rag.domain import Chunk, Reader
from agentic_rag.reading import current_reader


class Corpus:
    def __init__(self, chunks: Sequence[Chunk]) -> None:
        self._chunks = {chunk.id: chunk for chunk in chunks}
        self._wholes: dict[str, Chunk] = {}
        for _, group in groupby(chunks, key=lambda chunk: (chunk.document_id, chunk.section)):
            pieces = list(group)
            whole = _joined(pieces)
            self._wholes |= {piece.id: whole for piece in pieces} | {whole.id: whole}

    def __len__(self) -> int:
        return len(self._chunks)

    def current(self, chunk: Chunk) -> Chunk | None:
        """The chunk as it is indexed now, or `None` if it was changed or removed."""
        known = self._chunks.get(chunk.id)
        return known if known is not None and known.text == chunk.text else None

    def whole_section(self, chunk: Chunk) -> Chunk:
        """The section around a chunk. A section that was never split is the chunk itself."""
        return self._wholes.get(chunk.id, chunk)

    def text_of(self, chunk_id: str) -> str:
        return self._wholes[chunk_id].text if chunk_id in self._wholes else ""

    def roles(self) -> list[str]:
        """Every role that gives access to something."""
        return sorted({role for chunk in self._chunks.values() for role in chunk.access})

    def titles(self) -> list[str]:
        """The titles the current reader may know about. A title alone can say too much."""
        reader = current_reader()
        visible = {
            chunk.title
            for chunk in self._chunks.values()
            if chunk.may_be_read_by(reader) and chunk.is_valid_on(reader.day)
        }
        return sorted(visible)

    def hidden_from(self, reader: Reader) -> tuple[int, int]:
        """How many passages need another role, and how many more do not count on that day."""
        restricted = [c for c in self._chunks.values() if not c.may_be_read_by(reader)]
        others = [c for c in self._chunks.values() if c.may_be_read_by(reader)]
        return len(restricted), sum(not chunk.is_valid_on(reader.day) for chunk in others)


def _joined(pieces: list[Chunk]) -> Chunk:
    first, last = pieces[0], pieces[-1]
    if first is last:
        return first
    return replace(
        first,
        id=f"{first.id}-{last.id.rpartition('#')[2]}",  # `water#2-4` stands for three pieces.
        text="\n\n".join(piece.text for piece in pieces),
        context="",
    )
