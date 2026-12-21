"""Writing one line about each chunk, so that it can be found without its surroundings.

"The dose is doubled after three days" is useless on its own. The line says of which medicine.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import replace

import dspy

from agentic_rag.domain import Chunk, Document
from agentic_rag.steps.base import Step, StepSettings
from agentic_rag.steps.passages import passage, quoted


class DescribeChunksSignature(dspy.Signature):  # type: ignore[misc]
    """Write one short line about each passage of a document, for a search index.

    Say what the passage is about, with the names that a reader only knows from the text around
    it: which medicine, machine, place or person "it" is. Add the everyday words that someone
    would use to ask about it. Do not repeat the passage and do not add facts."""

    title: str = dspy.InputField()
    passages: str = dspy.InputField(desc="All passages of the document, numbered, in order")
    lines: list[str] = dspy.OutputField(desc="One line per passage, in the same order")


class DescribeChunks(Step):
    signature = DescribeChunksSignature

    def __init__(self, settings: StepSettings | None = None) -> None:
        super().__init__(settings)
        model = self._settings.lm.model if self._settings.lm else "default"
        recipe = f"{self.signature.instructions}\0{model}"
        self.version = "described-" + hashlib.sha256(recipe.encode()).hexdigest()[:12]

    def forward(self, document: Document, chunks: Sequence[Chunk]) -> list[str]:
        passages = quoted(
            passage(number, replace(chunk, valid_from=None))
            for number, chunk in enumerate(chunks, 1)
        )
        lines = [
            " ".join(line.split())
            for line in self.ask(title=document.title, passages=passages).lines
        ]
        # With a missing line, all later ones would belong to the wrong chunk. No line is better.
        return lines if len(lines) == len(chunks) else [""] * len(chunks)
