"""Reading passages and writing down the facts in them, for the graph."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import replace

import dspy
from pydantic import BaseModel, Field

from agentic_rag.domain import Chunk, Fact
from agentic_rag.steps.base import Step, StepSettings
from agentic_rag.steps.passages import passage, quoted


class StatedFact(BaseModel):
    """One link of the graph, as the model writes it."""

    passage: int = Field(description="Number of the passage that states it")
    subject: str = Field(description="A person, role, place, object, rule or value")
    relation: str = Field(description="A few words, such as `needs permission from`")
    object: str = Field(description="What the subject is related to")


class ExtractFactsSignature(dspy.Signature):  # type: ignore[misc]
    """List the facts in the passages as links between two things.

    The links are used to walk from one document to another, so names matter most. Use short
    names, singular and without an article, and give a thing the same name every time. Never use
    a pronoun or a description such as "the person". Replace it with the role or the object.

    Cover everything: who does, holds or allows what, where things are, when things happen, what
    must not be done, limits and amounts. Write one fact for every cell of a table, with the name
    of its row as the subject. Connect each rule to the situation in which it applies."""

    passages: str = dspy.InputField(desc="Numbered, each with its document and section")
    facts: list[StatedFact] = dspy.OutputField()


class ExtractFacts(Step):
    signature = ExtractFactsSignature

    def __init__(self, settings: StepSettings | None = None) -> None:
        super().__init__(settings)
        model = self._settings.lm.model if self._settings.lm else "default"
        recipe = f"{self.signature.instructions}\0{self.signature.model_json_schema()}\0{model}"
        self.version = hashlib.sha256(recipe.encode()).hexdigest()[:12]
        """Changes with the prompt and the model, so that an old graph is rebuilt."""

    def forward(self, chunks: Sequence[Chunk]) -> list[Fact]:
        passages = quoted(
            passage(number, replace(chunk, valid_from=None))
            for number, chunk in enumerate(chunks, 1)
        )
        return [
            Fact(chunks[fact.passage - 1].id, fact.subject, fact.relation, fact.object)
            for fact in self.ask(passages=passages).facts or []
            if 1 <= fact.passage <= len(chunks)
        ]
