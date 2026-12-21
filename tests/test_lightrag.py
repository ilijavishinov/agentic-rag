"""LightRAG passes the same contract as our own graph. Needs `uv sync --extra lightrag`."""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path
from typing import cast

import dspy
import pytest
from dspy.lm15 import Message, Request, Response, Usage

from agentic_rag.application import Application, EmptyIndexError
from agentic_rag.llm import CallLedger, Effort, LanguageModels
from agentic_rag.retrieval import HashingEmbedder, SearchQuery
from agentic_rag.settings import GraphName, Settings
from conftest import make_chunk
from graph_contract import MASTER, PATTERNS, GraphIndexContract, fill, found

pytest.importorskip("lightrag", reason="needs `uv sync --extra lightrag`")

from agentic_rag.retrieval.graph.lightrag import LightRagGraph


class ScriptedModel:
    """Answers in LightRAG's own format, with facts found by fixed patterns."""

    def __init__(self) -> None:
        self.calls = 0
        self.broken = False

    def __call__(self, system: str, prompt: str) -> str:
        self.calls += 1
        if self.broken:
            raise RuntimeError("No luck")
        rows = []
        for pattern in PATTERNS:
            for a, relation, b in re.findall(pattern, prompt):
                rows += [
                    ("entity", a, "Thing", a),
                    ("entity", b, "Thing", b),
                    ("relation", a, b, relation, f"{a} {relation} {b}"),
                ]
        return "\n".join([*("<|#|>".join(row) for row in rows), "<|COMPLETE|>"])


@pytest.fixture
def model_for_graph() -> ScriptedModel:
    return ScriptedModel()


@pytest.fixture
def graph(tmp_path: Path, model_for_graph: ScriptedModel) -> Iterator[LightRagGraph]:
    graph = LightRagGraph(tmp_path, model_for_graph, "scripted", HashingEmbedder())
    yield graph
    graph.close()


class TestLightRagGraph(GraphIndexContract):
    """The fixture `graph` above takes the place of the one in the contract."""


def test_one_call_per_passage_and_none_for_a_search(
    graph: LightRagGraph, model_for_graph: ScriptedModel
) -> None:
    fill(graph)
    assert model_for_graph.calls == 4
    found(graph, "Who may close the north bridge?")
    assert model_for_graph.calls == 4


def test_the_graph_survives_a_restart(
    graph: LightRagGraph, tmp_path: Path, model_for_graph: ScriptedModel
) -> None:
    fill(graph)
    before = found(graph, "Who may close the north bridge?")
    graph.close()
    again = LightRagGraph(tmp_path, model_for_graph, "scripted", HashingEmbedder())
    assert found(again, "Who may close the north bridge?") == before
    again.close()


def test_a_failed_extraction_keeps_the_old_version(
    graph: LightRagGraph, model_for_graph: ScriptedModel
) -> None:
    fill(graph)
    model_for_graph.broken = True
    with pytest.raises(RuntimeError, match="No luck"):
        graph.replace("people", "f9", [make_chunk("people", "The harbour master is Olu Dann.")])
    assert graph.fingerprints()["people"] == "f2"
    assert MASTER in found(graph, "Who may close the north bridge?")


class ScriptedModels:
    """Takes the place of `LanguageModels` and still sends everything through DSPy."""

    def __init__(self) -> None:
        self.ledger = CallLedger()
        self.script = ScriptedModel()

    def at(self, effort: Effort) -> dspy.LM:
        return dspy.LM("fake/model", engine=self, cache=False, num_retries=0)

    def complete(self, request: Request) -> Response:
        return Response(
            id=None,
            model="fake",
            message=Message.assistant(self.script(str(request.system), request.messages[-1].text)),
            finish_reason="stop",
            usage=Usage(input_tokens=1, output_tokens=1),
        )


def test_it_can_be_chosen_by_name(tmp_path: Path) -> None:
    documents = tmp_path / "documents"
    documents.mkdir()
    for name, text in {
        "bridges": "The north bridge may only be closed by the harbour master.",
        "people": "The harbour master is Mara Lind.",
        "ferries": "The ferry leaves at 08:30.",
    }.items():
        (documents / f"{name}.md").write_text(f"# {name.title()}\n\n{text}\n")
    settings = Settings(
        documents=documents,
        index=tmp_path / "index.db",
        lightrag=tmp_path / "lightrag",
        graph=GraphName.LIGHTRAG,
    )
    models = ScriptedModels()
    application = Application(settings, models=cast(LanguageModels, models))
    application.ingestion().run()
    with pytest.raises(EmptyIndexError, match="build-graph -g lightrag"):
        _ = application.retriever
    assert len(application.graph_builder().run().added) == 3
    assert application.graph_builder().run().unchanged == 3
    assert models.script.calls == 3

    assert application.graph is not None
    chunks = found(application.graph, "Who may close the north bridge?")
    assert {"bridges", "people"} == {chunk.document_id for chunk in chunks}
    hits = application.retriever.search(SearchQuery("Who may close the north bridge?", limit=2))
    assert [hit.chunk.document_id for hit in hits] == ["bridges", "people"]
    application.graph.close()
