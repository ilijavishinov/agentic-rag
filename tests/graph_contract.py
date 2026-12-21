"""What every GraphRAG must do to take part in this project.

To try another framework, write a `GraphIndex` for it and a class like this one:

    class TestMyGraph(GraphIndexContract):
        @pytest.fixture
        def graph(self) -> MyGraph: ...

The graph must be empty at the start of each test.
"""

from __future__ import annotations

import copy
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import date

from agentic_rag.domain import Chunk, Reader
from agentic_rag.retrieval import SearchQuery
from agentic_rag.retrieval.graph import GraphIndex
from conftest import make_chunk

BRIDGE = make_chunk("bridges", "The north bridge may only be closed by the harbour master.")
PAINT = make_chunk("bridges", "The south bridge is painted blue.", number=1, section="Paint")
MASTER = make_chunk("people", "The harbour master is Mara Lind.")
FERRY = make_chunk("ferries", "The ferry leaves at 08:30 and costs 4 coins.")

PATTERNS = (
    r"(north bridge) (may only be closed by) the (harbour master)",
    r"(south bridge) (is painted) (blue)",
    r"(harbour master) (is) (Mara Lind)",
    r"(ferry) (leaves at) (08:30)",
    r"(north bridge) (is made of) (copper)",
    r"(Pier \d+) (belongs to) the (harbour)",
    r"(Amber alarm|Amber alarms) (\w+) the (\w+)",
)
"""The facts in these passages, for a test that replaces the model."""


def fill(graph: GraphIndex) -> None:
    graph.replace("bridges", "f1", [BRIDGE, PAINT])
    graph.replace("people", "f2", [MASTER])
    graph.replace("ferries", "f3", [FERRY])


def found(graph: GraphIndex, text: str, **options: object) -> list[Chunk]:
    return [hit.chunk for hit in graph.search(SearchQuery(text, **options))]  # type: ignore[arg-type]


class GraphIndexContract:
    def test_a_search_returns_the_chunks_that_were_put_in(self, graph: GraphIndex) -> None:
        fill(graph)
        assert found(graph, "What does the ferry cost?")[0] == FERRY
        assert found(graph, "Which bridge is painted blue?")[0] == PAINT

    def test_a_search_follows_the_links_to_another_document(self, graph: GraphIndex) -> None:
        """The point of a graph: the second passage shares no important word with the question."""
        fill(graph)
        chunks = found(graph, "Who may close the north bridge?")
        assert BRIDGE in chunks
        assert MASTER in chunks
        assert FERRY not in chunks[:2]

    def test_a_replaced_document_leaves_nothing_behind(self, graph: GraphIndex) -> None:
        fill(graph)
        new = make_chunk("bridges", "The north bridge is made of copper.")
        graph.replace("bridges", "f4", [new])
        assert graph.fingerprints() == {"bridges": "f4", "people": "f2", "ferries": "f3"}
        chunks = found(graph, "What is the north bridge made of? Is it painted blue?")
        assert new in chunks
        assert BRIDGE not in chunks and PAINT not in chunks

    def test_the_same_text_can_be_read_again(self, graph: GraphIndex) -> None:
        """Happens for every document after a change of model or prompt."""
        fill(graph)
        graph.replace("people", "f5", [MASTER])
        assert graph.fingerprints()["people"] == "f5"
        assert MASTER in found(graph, "Who may close the north bridge?")

    def test_deleted_documents_are_gone(self, graph: GraphIndex) -> None:
        fill(graph)
        graph.delete(["ferries", "people"])
        graph.delete([])
        assert graph.fingerprints() == {"bridges": "f1"}
        assert found(graph, "What does the ferry cost?") == []
        assert MASTER not in found(graph, "Who may close the north bridge?")

    def test_the_limits_of_a_query_are_respected(self, graph: GraphIndex) -> None:
        fill(graph)
        question = "Who may close the north bridge?"
        assert len(found(graph, question, limit=1)) == 1
        assert MASTER not in found(graph, question, document_ids=frozenset({"bridges"}))
        assert found(graph, question, required_terms=("Mara",)) == [MASTER]

    def test_hits_are_ordered_and_unique(self, graph: GraphIndex) -> None:
        fill(graph)
        hits = graph.search(SearchQuery("Who may close the north bridge?"))
        assert [hit.score for hit in hits] == sorted((hit.score for hit in hits), reverse=True)
        assert len({hit.chunk.id for hit in hits}) == len(hits)

    def test_strange_queries_do_no_harm(self, graph: GraphIndex) -> None:
        assert found(graph, "ferry") == []  # Nothing was indexed yet.
        fill(graph)
        assert found(graph, "") == []
        assert found(graph, "who is it") == []
        found(graph, 'at 08:30 "or" (AND) bridge~ [x TO y] \\ ?*')

    def test_documents_can_arrive_at_the_same_time(self, graph: GraphIndex) -> None:
        chunks = [make_chunk(f"pier-{n}", f"Pier {n} belongs to the harbour.") for n in range(12)]
        with ThreadPoolExecutor(6) as pool:
            list(pool.map(lambda chunk: graph.replace(chunk.document_id, "f", [chunk]), chunks))
        assert len(graph.fingerprints()) == 12
        assert set(found(graph, "harbour", limit=20)) == set(chunks)

    def test_copied_programs_share_the_graph(self, graph: GraphIndex) -> None:
        assert copy.deepcopy(graph) is graph

    def test_only_what_the_reader_may_see_is_found(self, graph: GraphIndex) -> None:
        fill(graph)
        secret = replace(MASTER, access=("harbour",))
        graph.replace("people", "f6", [secret])
        question = "Who may close the north bridge?"
        assert "people" not in {chunk.document_id for chunk in found(graph, question)}
        reader = Reader(frozenset({"harbour"}))
        assert secret in found(graph, question, reader=reader)

    def test_only_what_counts_on_that_day_is_found(self, graph: GraphIndex) -> None:
        fill(graph)
        old = replace(MASTER, valid_from=date(2023, 1, 1), valid_until=date(2024, 1, 1))
        graph.replace("people", "f7", [old])
        question = "Who may close the north bridge?"
        for day, visible in {date(2023, 6, 1): True, date(2024, 1, 1): False}.items():
            assert (old in found(graph, question, reader=Reader(on=day))) is visible
