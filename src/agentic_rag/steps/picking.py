"""Choosing whole documents after a first, broad search."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import dspy

from agentic_rag.domain import SearchHit
from agentic_rag.steps.base import Step


class PickDocumentsSignature(dspy.Signature):  # type: ignore[misc]
    """Choose the documents that deserve a closer look.

    Pick every document that probably holds part of the answer, including one that only
    explains a role or a thing mentioned in another document."""

    question: str = dspy.InputField()
    candidates: str = dspy.InputField(desc="Document ids with a short excerpt from each")
    document_ids: list[str] = dspy.OutputField(desc="Ids copied exactly, best first, at most 3")


class PickDocuments(Step):
    signature = PickDocumentsSignature

    def __init__(self, *args: Any, max_documents: int = 3, excerpt_length: int = 200) -> None:
        super().__init__(*args)
        self._max_documents = max_documents
        self._excerpt_length = excerpt_length

    def forward(self, question: str, hits: Sequence[SearchHit]) -> list[str]:
        """Return the chosen ids. Ids that were not offered are dropped."""
        excerpts: dict[str, str] = {}
        for hit in hits:
            text = " ".join(hit.chunk.text.split())[: self._excerpt_length]
            excerpts.setdefault(hit.chunk.document_id, f"{hit.chunk.title}: {text}")
        candidates = "\n".join(f"{key} | {excerpt}" for key, excerpt in excerpts.items())
        chosen = self.ask(question=question, candidates=candidates).document_ids
        return [key for key in dict.fromkeys(chosen) if key in excerpts][: self._max_documents]

    def describe(self, **inputs: Any) -> str:
        return "Choosing documents to read more closely"
