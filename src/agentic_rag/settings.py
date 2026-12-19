"""Everything that can be adjusted, in one place."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Settings:
    """Paths are relative to the folder you run the program from."""

    documents: Path = Path("data/handbook")
    index: Path = Path("data/index.db")
    questions: Path = Path("data/questions.json")
    prompts: Path = Path("prompts")

    model: str = "claude-sonnet-5-5"

    chunk_tokens: int = 200
    max_deleted_share: float = 0.3

    results_per_search: int = 4
    keyword_weight: float = 1.0
    vector_weight: float = 1.0
    rerank: bool = False

    max_hops: int = 3
    max_agent_turns: int = 6
