"""Numbered passages, and the check that every citation points to one of them."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

from agentic_rag.domain import Chunk, Citation, SearchHit
from agentic_rag.steps.passages import as_quote, passage, quoted
from agentic_rag.text import count_tokens
from agentic_rag.tracing import Technique, stage

_MARKER = re.compile(r"\s*\[(\d+(?:\s*,\s*\d+)*)\]")


@dataclass(frozen=True, slots=True)
class Selection:
    """What goes into a prompt."""

    sent: tuple[int, ...]
    """Passage numbers, strongest first."""
    left_out: tuple[int, ...]
    tokens: int


class Evidence:
    """The passages collected for one question.

    A chunk keeps its number however often it is found again, so a citation written early
    in a long run still means the same passage at the end.
    """

    def __init__(self, max_tokens: int = 1500) -> None:
        """`max_tokens` limits what one prompt gets, not what is collected."""
        self._max_tokens = max_tokens
        self._numbers: dict[str, int] = {}
        self._chunks: list[Chunk] = []
        self._searches: list[str] = []
        self._strength: dict[int, float] = defaultdict(float)

    def add(self, search: str, hits: Iterable[SearchHit]) -> list[int]:
        """Record a search and its hits, best first. Returns the numbers of the hits."""
        self._searches.append(search)
        numbers = []
        for place, hit in enumerate(hits, start=1):
            if hit.chunk.id not in self._numbers:
                self._chunks.append(hit.chunk)
                self._numbers[hit.chunk.id] = len(self._chunks)
            number = self._numbers[hit.chunk.id]
            # Scores of different searches cannot be compared, but places can. A passage that
            # several searches found adds up.
            self._strength[number] += 1 / (2 + place)
            numbers.append(number)
        return numbers

    @property
    def chunks(self) -> tuple[Chunk, ...]:
        return tuple(self._chunks)

    @property
    def searches(self) -> tuple[str, ...]:
        return tuple(self._searches)

    def select(self, numbers: Iterable[int] | None = None) -> Selection:
        """The strongest passages that fit, of all or of the given ones. At least one."""
        wanted = range(1, len(self._chunks) + 1) if numbers is None else dict.fromkeys(numbers)
        sent: list[int] = []
        left_out: list[int] = []
        tokens = 0
        for number in sorted(wanted, key=lambda n: (-self._strength[n], n)):
            size = count_tokens(self._chunks[number - 1].text)
            if sent and tokens + size > self._max_tokens:
                left_out.append(number)
                continue
            sent.append(number)
            tokens += size
        return Selection(tuple(sent), tuple(left_out), tokens)

    def render(self, numbers: Iterable[int] | None = None) -> str:
        """The passages as prompt text, strongest first."""
        chosen = self.select(numbers).sent
        return quoted(passage(number, self._chunks[number - 1]) for number in chosen)

    def for_answer(self, numbers: Iterable[int] | None = None) -> str:
        """Like `render`, for the prompt that writes an answer. Reports what was sent."""
        with stage(Technique.CONTEXT) as this:
            choice = self.select(numbers)
            chunks = {number: self._chunks[number - 1] for number in choice.sent}
            changed = [
                chunk.source for chunk in chunks.values() if as_quote(chunk.text) != chunk.text
            ]
            this.note(
                f"{len(choice.sent)} passages, about {choice.tokens} of {self._max_tokens} tokens",
                sent=[{"number": n, "id": c.id, "source": c.source} for n, c in chunks.items()],
                left_out=[self._chunks[number - 1].id for number in choice.left_out],
            )
            if changed:
                this.note(neutralized=changed)
            return quoted(passage(number, chunk) for number, chunk in chunks.items())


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
