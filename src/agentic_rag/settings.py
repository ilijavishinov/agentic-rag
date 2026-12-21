"""Everything that can be adjusted, in one place."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path


class GraphName(StrEnum):
    """The GraphRAGs that can be chosen by name."""

    NEO4J = "neo4j"
    """Our own, see `Neo4jGraph`. Needs a server."""
    LIGHTRAG = "lightrag"
    """A framework, see `LightRagGraph`. Needs `uv sync --extra lightrag`."""


class RerankerName(StrEnum):
    """The rerankers that can be chosen by name."""

    CLAUDE = "claude"
    """One more model call per search, see `RerankPassages`."""
    CROSS_ENCODER = "cross-encoder"
    """A small local model, see `CrossEncoderReranker`. Needs `uv sync --extra cross-encoder`."""


@dataclass(frozen=True, slots=True)
class Settings:
    """Paths are relative to the folder you run the program from."""

    documents: Path = Path("data/handbook")
    index: Path = Path("data/index.db")
    questions: Path = Path("data/questions.json")
    prompts: Path = Path("prompts")
    lightrag: Path = Path("data/lightrag")
    local_models: Path = Path("data/models")

    model: str = "claude-sonnet-5-5"

    chunk_tokens: int = 200
    max_deleted_share: float = 0.3

    results_per_search: int = 4
    keyword_weight: float = 1.0
    vector_weight: float = 1.0
    rerank: RerankerName | None = None
    """Who gives the search results a second look."""
    cross_encoder: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    """English, 80 MB. Any cross-encoder that fastembed knows works as well."""
    graph: GraphName | None = None
    """Which graph to search in addition to keywords and vectors."""
    graph_weight: float = 2.0
    """Compared with keywords and vectors together, which count as one."""
    graph_extra_results: int = 2
    """The graph finds connected passages, which come on top of the directly matching ones."""

    max_hops: int = 3
    max_agent_turns: int = 6
