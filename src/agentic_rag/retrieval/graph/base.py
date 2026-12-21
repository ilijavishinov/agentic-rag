"""The interface that makes one GraphRAG replaceable by another."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Sequence

from agentic_rag.domain import Chunk
from agentic_rag.retrieval.base import Retriever


class GraphUnavailableError(RuntimeError):
    """The graph cannot be reached, for example because its server is not running."""


class GraphIndex(Retriever):
    """A complete GraphRAG: it builds its graph from chunks and searches it.

    The interface says nothing about entities, prompts or databases, because every framework
    has its own. It only fixes what the rest of the project relies on: documents can be replaced
    one by one, and a search returns the chunks that were put in. Citations need exactly those.

    To use another framework, subclass this, let the tests in `tests/graph_contract.py` run
    against it, and pass it to `Application` or add it to `GraphName`.
    """

    @property
    @abstractmethod
    def version(self) -> str:
        """Changes whenever the same chunks would give a different graph."""

    @abstractmethod
    def fingerprints(self) -> dict[str, str]:
        """Document id to the fingerprint it was indexed with."""

    @abstractmethod
    def replace(self, document_id: str, fingerprint: str, chunks: Sequence[Chunk]) -> None:
        """Swap in the new version of a document, completely or not at all.

        May be called from several threads at once, because this is where models are called.
        """

    @abstractmethod
    def delete(self, document_ids: Sequence[str]) -> None: ...

    def close(self) -> None:
        """Give connections back. Does nothing unless a subclass needs it."""
        return None
