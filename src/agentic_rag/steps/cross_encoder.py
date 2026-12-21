"""Reranking with a small model on this computer. Needs `uv sync --extra cross-encoder`.

A cross-encoder reads the question and a passage together and returns a number. It writes no text,
so it has no prompt, and it needs milliseconds where a language model needs seconds.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Protocol, Self

from agentic_rag.domain import SearchHit


class PairScorer(Protocol):
    def __call__(self, question: str, passages: Sequence[str]) -> Sequence[float]:
        """One number per passage, higher for more helpful ones. Only their order matters."""
        ...


class RerankerUnavailableError(RuntimeError):
    """The reranker is not installed, or its model could not be loaded."""


class CrossEncoderReranker:
    """A `Reranker` that orders the passages by the scores of a cross-encoder.

    The model is loaded by the first search that needs it. Optimizers copy whole programs and
    several workflows may share one reranker, so a copy is the same object with the same model.
    """

    def __init__(self, load: Callable[[], PairScorer]) -> None:
        self._load = load
        self._loading = threading.Lock()
        self._scorer: PairScorer | None = None
        self._failure: Exception | None = None

    @classmethod
    def from_fastembed(cls, model: str, folder: Path) -> Self:
        """`folder` keeps the model, which is downloaded once.

        A missing package is reported here and not by the first search, because `Search` goes on
        without a reranker that fails.
        """
        try:
            from fastembed.rerank.cross_encoder import TextCrossEncoder
        except ModuleNotFoundError as error:
            raise RerankerUnavailableError(
                "The cross-encoder is not installed. Run `uv sync --extra cross-encoder` first."
            ) from error

        def load() -> PairScorer:
            encoder = TextCrossEncoder(model, cache_dir=str(folder))
            return lambda question, passages: list(encoder.rerank(question, list(passages)))

        return cls(load)

    def __call__(self, question: str, hits: Sequence[SearchHit]) -> list[int]:
        scores = self._model()(question, [hit.chunk.searchable_text for hit in hits])
        return sorted(range(len(hits)), key=lambda position: -scores[position])

    def __deepcopy__(self, memo: dict[int, Any]) -> Self:
        return self

    def _model(self) -> PairScorer:
        with self._loading:
            # Only one attempt. A failed download takes a while, and every search would wait for it.
            if self._scorer is None and self._failure is None:
                try:
                    self._scorer = self._load()
                except Exception as error:
                    self._failure = error
            if self._scorer is None:
                raise RerankerUnavailableError(
                    f"The cross-encoder could not be loaded: {self._failure}"
                ) from self._failure
            return self._scorer
