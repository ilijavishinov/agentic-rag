"""The search interface and the query it takes."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from typing import Any, Literal, Self

from agentic_rag.domain import Chunk, Reader, SearchHit
from agentic_rag.text import contains_term


@dataclass(frozen=True, slots=True)
class SearchQuery:
    """What to look for, and which chunks are allowed as results."""

    text: str
    limit: int = 5
    required_terms: tuple[str, ...] = ()
    """Words that should literally appear in a result, such as a product name."""
    match: Literal["all", "any"] = "all"
    document_ids: frozenset[str] | None = None
    """Search only these documents. `None` means all of them."""
    reader: Reader = field(default_factory=Reader)
    """Passages this reader may not see, or that do not count on that day, are never results."""

    def allows(self, chunk: Chunk) -> bool:
        if not chunk.may_be_read_by(self.reader) or not chunk.is_valid_on(self.reader.day):
            return False
        if self.document_ids is not None and chunk.document_id not in self.document_ids:
            return False
        if not self.required_terms:
            return True
        found = (contains_term(chunk.searchable_text, term) for term in self.required_terms)
        return all(found) if self.match == "all" else any(found)

    def with_limit(self, limit: int) -> SearchQuery:
        return replace(self, limit=limit)

    def relaxations(self) -> Iterator[SearchQuery]:
        """Looser versions of this query, strictest first.

        The document filter and the reader are never loosened: they are decisions, not guesses.
        """
        if len(self.required_terms) > 1 and self.match == "all":
            yield replace(self, match="any")
        if self.required_terms:
            yield replace(self, required_terms=())


class Retriever(ABC):
    """Anything that can answer a search query.

    Retrievers hold an index but no conversation state, so one instance is safely shared.
    Optimizers deep-copy whole programs; sharing keeps them from copying the index each time.
    """

    @abstractmethod
    def search(self, query: SearchQuery) -> list[SearchHit]:
        """Return at most `query.limit` hits, best first."""

    def __deepcopy__(self, memo: dict[int, Any]) -> Self:
        return self
