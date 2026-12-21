"""Our GraphRAG on a real Neo4j server.

`uv run pytest -m neo4j` starts a server of its own, with separate data and ports, so the graph you
built is never touched. The first run downloads Neo4j, see `scripts/local_neo4j.py`.
"""

from __future__ import annotations

import re
import socket
from collections.abc import Iterator, Sequence
from dataclasses import replace
from typing import Any

import pytest
from neo4j import Driver, GraphDatabase
from typer.testing import CliRunner

from agentic_rag.cli import app
from agentic_rag.domain import Chunk, Fact, Reader
from agentic_rag.retrieval import SearchQuery
from agentic_rag.retrieval.graph import GraphUnavailableError, Neo4jGraph, Neo4jSettings
from conftest import FakeModel, make_chunk
from graph_contract import BRIDGE, MASTER, PATTERNS, GraphIndexContract, fill, found
from local_neo4j import PASSWORD, Server

pytestmark = pytest.mark.neo4j


class ScriptedFacts:
    """Finds facts with fixed patterns, where the real extractor asks a model."""

    version = "scripted"

    def __call__(self, chunks: Sequence[Chunk]) -> list[Fact]:
        return [
            Fact(chunk.id, *match.groups())
            for chunk in chunks
            for pattern in PATTERNS
            for match in re.finditer(pattern, chunk.text)
        ]


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


@pytest.fixture(scope="module")
def server(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Neo4jSettings]:
    server = Server(tmp_path_factory.mktemp("neo4j"), _free_port(), _free_port())
    server.start()
    try:
        yield Neo4jSettings(uri=server.uri, password=PASSWORD)
    finally:
        server.stop()


@pytest.fixture
def database(server: Neo4jSettings) -> Iterator[Driver]:
    """Direct access to the test server, emptied before each test."""
    with GraphDatabase.driver(server.uri, auth=(server.user, server.password)) as driver:
        driver.execute_query("MATCH (n) DETACH DELETE n")
        yield driver


@pytest.fixture
def graph(server: Neo4jSettings, database: Driver) -> Iterator[Neo4jGraph]:
    graph = Neo4jGraph(server, ScriptedFacts())
    yield graph
    graph.close()


def _names(database: Driver) -> set[str]:
    return {
        row["name"]
        for row in database.execute_query("MATCH (e:RagEntity) RETURN e.name AS name")[0]
    }


class TestNeo4jGraph(GraphIndexContract):
    """The fixture `graph` above takes the place of the one in the contract."""


def test_things_are_shared_between_documents_and_removed_with_the_last(
    graph: Neo4jGraph, database: Driver
) -> None:
    fill(graph)
    graph.delete(["bridges"])
    assert {name.casefold().removeprefix("the ") for name in _names(database)} == {
        "harbour master",
        "mara lind",
        "ferry",
        "08:30",
    }
    graph.delete(["people", "ferries"])
    assert _names(database) == set()


def test_similar_names_are_connected(graph: Neo4jGraph) -> None:
    start = make_chunk("trips", "Amber alarms follow the silence.")
    end = make_chunk("levels", "Amber alarm gathers the team.")
    graph.replace("trips", "f", [start])
    graph.replace("levels", "f", [end])
    assert set(found(graph, "What happens after silence?")) == {start, end}


def test_hidden_facts_do_not_lead_the_way(graph: Neo4jGraph) -> None:
    """Hiding passages is not enough: a secret link would still connect two public ones."""
    copper = make_chunk("metals", "The north bridge is made of copper.")
    graph.replace("metals", "f", [copper])
    graph.replace("bridges", "f", [replace(BRIDGE, access=("harbour",))])
    graph.replace("people", "f", [MASTER])
    question = "Is the north bridge made of copper?"
    assert found(graph, question) == [copper]
    assert MASTER in found(graph, question, reader=Reader(frozenset({"harbour"})))


def test_a_failed_extraction_keeps_the_old_version(
    graph: Neo4jGraph, server: Neo4jSettings
) -> None:
    class Broken(ScriptedFacts):
        def __call__(self, chunks: Sequence[Chunk]) -> list[Fact]:
            raise RuntimeError("No luck")

    fill(graph)
    broken = Neo4jGraph(server, Broken())
    with pytest.raises(RuntimeError, match="No luck"):
        broken.replace("bridges", "f9", [BRIDGE])
    broken.close()
    assert graph.fingerprints()["bridges"] == "f1"
    assert BRIDGE in found(graph, "Who may close the north bridge?")


def test_other_data_in_the_database_is_left_alone(graph: Neo4jGraph, database: Driver) -> None:
    database.execute_query(
        "CREATE (:Entity {name: 'mine'})-[:RELATED]->(:Document {id: 'bridges'})"
    )
    fill(graph)
    graph.delete(["bridges", "people", "ferries"])
    count = database.execute_query(
        "MATCH (a:Entity)-[r:RELATED]->(b:Document) RETURN count(r) AS n"
    )
    assert count[0][0]["n"] == 1


def test_an_unreachable_server_is_explained(server: Neo4jSettings) -> None:
    nobody = Neo4jGraph(Neo4jSettings(uri=f"bolt://127.0.0.1:{_free_port()}"), ScriptedFacts())
    with pytest.raises(GraphUnavailableError, match=r"local_neo4j\.py start"):
        nobody.search(SearchQuery("ferry"))
    stranger = Neo4jGraph(Neo4jSettings(uri=server.uri, password="wrong"), ScriptedFacts())
    with pytest.raises(GraphUnavailableError, match="NEO4J_PASSWORD"):
        stranger.fingerprints()


def test_the_whole_way_from_the_handbook_to_an_answer(
    fake: FakeModel, server: Neo4jSettings, database: Driver, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One search finds a name that the question gives no hint of."""
    monkeypatch.setenv("NEO4J_URI", server.uri)
    facts = {
        "needs written permission from the winter lead": (
            "Opening the engine block",
            "needs permission from",
            "Winter lead",
        ),
        "| Winter lead | Ilse Marten |": ("Winter lead", "is held by", "Ilse Marten"),
    }

    def extract(prompt: str) -> dict[str, Any]:
        passages = re.findall(r"\[(\d+)\] (.*?)(?=\n\n\[\d+\] |\Z)", prompt, re.DOTALL)
        return {
            "facts": [
                {"passage": int(number), "subject": a, "relation": b, "object": c}
                for number, text in passages
                for evidence, (a, b, c) in facts.items()
                if evidence in text
            ]
        }

    def answer(prompt: str) -> dict[str, Any]:
        found = re.search(r"\[(\d+)\] Station Roles > Who holds which role", prompt)
        text = f"Ilse Marten [{found[1]}]." if found else "Not stated."
        return {"answer": text, "answered": bool(found)}

    fake.on("facts", extract).on("answer", answer)

    def run(*arguments: str) -> str:
        result = CliRunner().invoke(app, arguments)
        assert result.exit_code == 0, result.output
        return result.output

    question = "Who must allow someone to open an engine block?"
    run("ingest")
    early = CliRunner().invoke(app, ["search", question, "-g", "neo4j"])
    assert early.exit_code == 1
    assert "build-graph" in early.output
    assert "36 added" in run("build-graph")
    assert len(fake.prompts_for("facts")) == 36
    assert "36 unchanged" in run("build-graph")
    assert len(fake.prompts_for("facts")) == 36

    assert "Not stated." in run("ask", question, "-w", "standard")
    output = run("ask", question, "-w", "standard", "-g", "neo4j")
    assert "Ilse Marten" in output
    assert "Station Roles > Who holds which role" in output
    assert "out of date" not in output

    with open("data/handbook/radio.md", "a") as file:
        file.write("\n## News\n\nThe radio is new.\n")
    run("ingest")
    assert "out of date for 1 documents" in run("search", "radio", "-g", "neo4j")
