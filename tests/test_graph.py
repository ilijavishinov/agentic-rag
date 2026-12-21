"""The graph without Neo4j: the ranking, the extraction, the builder and the wiring."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from agentic_rag.application import Application, EmptyIndexError
from agentic_rag.domain import Chunk, Document, Fact, SearchHit
from agentic_rag.ingestion import GraphBuilder, MassDeletionError
from agentic_rag.retrieval import KnowledgeStore, SearchQuery
from agentic_rag.retrieval.graph import GraphIndex, GraphUnavailableError, rank_by_links
from agentic_rag.settings import GraphName, Settings
from agentic_rag.steps import ExtractFacts
from agentic_rag.text import tokenize
from conftest import DATA, FakeModel, make_chunk
from graph_contract import BRIDGE, FERRY, MASTER, PAINT, GraphIndexContract


class WordGraph(GraphIndex):
    """The smallest GraphRAG: words are the things, and every chunk is linked to its words.

    It shows that the interface does not depend on Neo4j, and lets the other tests run offline.
    """

    def __init__(self, version: str = "words-1") -> None:
        self._version = version
        self._documents: dict[str, tuple[str, list[Chunk]]] = {}

    @property
    def version(self) -> str:
        return self._version

    def fingerprints(self) -> dict[str, str]:
        return {key: fingerprint for key, (fingerprint, _) in self._documents.items()}

    def replace(self, document_id: str, fingerprint: str, chunks: Sequence[Chunk]) -> None:
        self._documents[document_id] = (fingerprint, list(chunks))

    def delete(self, document_ids: Sequence[str]) -> None:
        for key in document_ids:
            del self._documents[key]

    def search(self, query: SearchQuery) -> list[SearchHit]:
        chunks = {chunk.id: chunk for _, group in self._documents.values() for chunk in group}
        links = [
            (chunk.id, word)
            for chunk in chunks.values()
            for word in tokenize(chunk.searchable_text)
        ]
        known = {word for _, word in links}
        seeds = {word: 1.0 for word in tokenize(query.text) if word in known}
        scores = rank_by_links(seeds, links)
        hits = [
            SearchHit(chunks[key], score)
            for key, score in scores.items()
            if key in chunks and score > 0 and query.allows(chunks[key])
        ]
        return sorted(hits, key=lambda hit: (-hit.score, hit.chunk.id))[: query.limit]


class TestWordGraph(GraphIndexContract):
    @pytest.fixture
    def graph(self) -> WordGraph:
        return WordGraph()


def test_importance_flows_along_the_links() -> None:
    chain = [("start", "near"), ("near", "far"), ("other", "island")]
    scores = rank_by_links({"start": 2.0}, chain)
    assert scores["near"] > scores["far"] > 0
    assert scores["island"] == 0
    assert sum(scores.values()) == pytest.approx(1)


def test_a_thing_with_many_links_gives_little_to_each() -> None:
    hub = [("hub", f"leaf-{n}") for n in range(20)]
    scores = rank_by_links({"hub": 1.0, "rare": 1.0}, [*hub, ("rare", "friend")])
    assert scores["friend"] > 5 * scores["leaf-0"]


def test_ranking_handles_missing_links_and_seeds() -> None:
    assert rank_by_links({}, [("a", "b")]) == {}
    assert rank_by_links({"alone": 3.0}, []) == {"alone": pytest.approx(1)}
    assert rank_by_links({"a": 1.0}, [("a", "a")]) == {"a": pytest.approx(1)}


def test_facts_are_tied_to_their_passage(model: FakeModel) -> None:
    facts = [
        {"passage": 2, "subject": "Harbour master", "relation": "is", "object": "Mara Lind"},
        {"passage": 7, "subject": "Nobody", "relation": "said", "object": "this"},
    ]
    model.on("facts", {"facts": facts})
    extract = ExtractFacts()
    assert extract([BRIDGE, MASTER]) == [Fact(MASTER.id, "Harbour master", "is", "Mara Lind")]
    assert "[2] People\nThe harbour master is Mara Lind." in model.prompts_for("facts")[0]


def test_a_new_prompt_changes_the_version() -> None:
    class Other(ExtractFacts):
        signature = ExtractFacts.signature.with_instructions("List everything.")

    assert ExtractFacts().version == ExtractFacts().version != Other().version


@pytest.fixture
def store() -> KnowledgeStore:
    store = KnowledgeStore()
    for chunks in ([BRIDGE, PAINT], [MASTER], [FERRY]):
        _store(store, chunks)
    return store


def _store(store: KnowledgeStore, chunks: list[Chunk]) -> None:
    document = Document(chunks[0].document_id, chunks[0].title, "")
    store.replace(document, "any", chunks, np.zeros((len(chunks), 2), dtype=np.float32))


def test_only_changed_documents_are_sent_to_the_graph(store: KnowledgeStore) -> None:
    graph, done = WordGraph(), list[str]()
    builder = GraphBuilder(store, graph)
    assert set(builder.run(on_document=done.append).added) == {"bridges", "people", "ferries"}
    assert sorted(done) == ["bridges", "ferries", "people"]
    assert builder.run().unchanged == 3

    _store(store, [make_chunk("people", "The harbour master is Olu Dann.")])
    store.delete(["ferries"])
    pending = builder.pending()
    assert (pending.updated, pending.deleted, pending.unchanged) == (("people",), ("ferries",), 1)
    assert builder.run(allow_mass_deletion=True) == pending
    assert builder.pending().unchanged == 2


def test_a_different_recipe_rebuilds_the_graph(store: KnowledgeStore) -> None:
    graph = WordGraph()
    GraphBuilder(store, graph).run()
    graph._version = "words-2"
    assert len(GraphBuilder(store, graph).pending().updated) == 3


def test_an_empty_index_does_not_empty_the_graph() -> None:
    """The graph costs model calls, so a lost index file must not delete it."""
    graph = WordGraph()
    for number in range(6):
        graph.replace(f"d{number}", "f", [make_chunk(f"d{number}", "text")])
    with pytest.raises(MassDeletionError):
        GraphBuilder(KnowledgeStore(), graph).run()
    assert len(graph.fingerprints()) == 6


def test_a_failure_keeps_what_is_finished(store: KnowledgeStore) -> None:
    class Fragile(WordGraph):
        broken = True

        def replace(self, document_id: str, fingerprint: str, chunks: Sequence[Chunk]) -> None:
            if self.broken and document_id == "people":
                raise RuntimeError("No luck")
            super().replace(document_id, fingerprint, chunks)

    graph = Fragile()
    with pytest.raises(RuntimeError, match="No luck"):
        GraphBuilder(store, graph, threads=1).run()
    graph.broken = False
    report = GraphBuilder(store, graph).run()
    assert "people" in report.added
    assert report.unchanged == 3 - len(report.added)


def test_the_graph_joins_the_search_when_it_is_given(tmp_path: Path) -> None:
    settings = Settings(documents=DATA / "handbook", index=tmp_path / "index.db")
    query = SearchQuery("runway measured at five points", limit=10)

    class OneAnswer(WordGraph):
        """Always finds one passage that no search for words would return."""

        def search(self, query: SearchQuery) -> list[SearchHit]:
            chunks = [chunk for _, group in self._documents.values() for chunk in group]
            return [SearchHit(chunk, 1.0) for chunk in chunks if "peanut" in chunk.text.lower()][:1]

    graph = OneAnswer()
    application = Application(settings, graph=graph)
    application.ingestion().run()
    with pytest.raises(EmptyIndexError, match="build-graph"):
        _ = application.retriever
    application.graph_builder().run()
    top = [hit.chunk.document_id for hit in application.retriever.search(query.with_limit(2))]
    assert sorted(top) == ["kitchen", "supply-flights"]

    plain = Application(settings)
    assert plain.graph is None
    assert "kitchen" not in {hit.chunk.document_id for hit in plain.retriever.search(query)}


def test_a_missing_framework_is_explained(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delitem(sys.modules, "agentic_rag.retrieval.graph.lightrag", raising=False)
    monkeypatch.setitem(sys.modules, "lightrag", None)
    with pytest.raises(GraphUnavailableError, match="--extra lightrag"):
        _ = Application(Settings(graph=GraphName.LIGHTRAG)).graph
