"""Turning text into vectors."""

from __future__ import annotations

import math
import zlib
from collections import Counter
from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from agentic_rag.text import tokenize

type Vectors = NDArray[np.float32]


class Embedder(Protocol):
    @property
    def version(self) -> str:
        """Changes whenever the same text would get a different vector."""
        ...

    def embed(self, texts: Sequence[str]) -> Vectors:
        """One row per text, each of length one, so a dot product is the cosine."""
        ...


class HashingEmbedder:
    """Character n-grams hashed into a fixed number of slots. No model, no download.

    It sees that `repair` and `repairs` or `antenna` and `antennas` are close, which plain
    keyword search misses. It does NOT know that `doctor` and `physician` mean the same.
    For that you need a trained model: see `DspyEmbedder`.
    """

    def __init__(self, dimensions: int = 2048, sizes: tuple[int, ...] = (3, 4, 5)) -> None:
        self._dimensions = dimensions
        self._sizes = sizes

    @property
    def version(self) -> str:
        return f"hashing-{self._dimensions}-{'.'.join(map(str, self._sizes))}"

    def embed(self, texts: Sequence[str]) -> Vectors:
        vectors = np.zeros((len(texts), self._dimensions), dtype=np.float32)
        for row, text in enumerate(texts):
            for gram, count in Counter(self._grams(text)).items():
                digest = zlib.crc32(gram.encode())
                # One bit of the hash picks a sign, so collisions tend to cancel out.
                sign = 1.0 if digest & 1 else -1.0
                vectors[row, (digest >> 1) % self._dimensions] += sign * (1 + math.log(count))
        return _unit_length(vectors)

    def _grams(self, text: str) -> list[str]:
        return [
            padded[start : start + size]
            for padded in (f"<{word}>" for word in tokenize(text))
            for size in self._sizes
            for start in range(len(padded) - size + 1)
        ]


class DspyEmbedder:
    """Adapts any `dspy.Embedder`, for example one that calls an embedding API."""

    def __init__(self, embedder: Any, version: str) -> None:
        self._embedder = embedder
        self.version = version

    def embed(self, texts: Sequence[str]) -> Vectors:
        return _unit_length(np.asarray(self._embedder(list(texts)), dtype=np.float32))


def _unit_length(vectors: Vectors) -> Vectors:
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.asarray(vectors / np.where(lengths == 0, 1, lengths), dtype=np.float32)
