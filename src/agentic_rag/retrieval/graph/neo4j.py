"""Our own GraphRAG on Neo4j.

Building: a model reads each document and lists facts, such as "engine block - needs permission
from - winter lead". The things become nodes, the facts become links, and every thing is linked to
the chunks that mention it.

Searching: find the things the question names, walk a few links from there, and return the chunks
that are best connected to them. That reaches a chunk about the winter lead from a question about
the engine block, although the two share no word. No model is needed for a search.
"""

from __future__ import annotations

import os
import re
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import batched
from typing import Any, Protocol, Self

from neo4j import Driver, GraphDatabase, ManagedTransaction
from neo4j.exceptions import AuthError, ServiceUnavailable

from agentic_rag.domain import Chunk, Fact, SearchHit
from agentic_rag.retrieval.base import SearchQuery
from agentic_rag.retrieval.graph.base import GraphIndex, GraphUnavailableError
from agentic_rag.retrieval.graph.ranking import rank_by_links
from agentic_rag.text import tokenize
from agentic_rag.tracing import note

# The labels start with `Rag`, so that this project never touches other data in the same database.
_SCHEMA = (
    "CREATE CONSTRAINT rag_document IF NOT EXISTS FOR (d:RagDocument) REQUIRE d.id IS UNIQUE",
    "CREATE CONSTRAINT rag_chunk IF NOT EXISTS FOR (c:RagChunk) REQUIRE c.id IS UNIQUE",
    "CREATE CONSTRAINT rag_entity IF NOT EXISTS FOR (e:RagEntity) REQUIRE e.key IS UNIQUE",
    # The English analyzer reduces words to their stem, so "generators" finds "generator".
    """CREATE FULLTEXT INDEX rag_entity_name IF NOT EXISTS FOR (e:RagEntity) ON EACH [e.name]
       OPTIONS {indexConfig: {`fulltext.analyzer`: 'english'}}""",
    """CREATE FULLTEXT INDEX rag_fact IF NOT EXISTS FOR ()-[r:RELATED]-() ON EACH [r.text]
       OPTIONS {indexConfig: {`fulltext.analyzer`: 'english'}}""",
)

_REMOVE_DOCUMENTS = """
MATCH (d:RagDocument) WHERE d.id IN $ids
OPTIONAL MATCH (c:RagChunk)-[:PART_OF]->(d)
DETACH DELETE c, d
"""
_REMOVE_FACTS = "MATCH (:RagEntity)-[r:RELATED]->() WHERE r.document_id IN $ids DELETE r"
_REMOVE_UNMENTIONED = "MATCH (e:RagEntity) WHERE NOT (e)<-[:MENTIONS]-() DETACH DELETE e"

_ADD_DOCUMENT = """
CREATE (d:RagDocument {id: $id, fingerprint: $fingerprint})
SET d += $rules
WITH d UNWIND $chunks AS chunk
CREATE (c:RagChunk)-[:PART_OF]->(d) SET c = chunk
"""
_ADD_FACTS = """
UNWIND $facts AS fact
MATCH (c:RagChunk {id: fact.chunk_id})
MERGE (s:RagEntity {key: fact.subject_key}) ON CREATE SET s.name = fact.subject
MERGE (o:RagEntity {key: fact.object_key}) ON CREATE SET o.name = fact.object
MERGE (c)-[:MENTIONS]->(s)
MERGE (c)-[:MENTIONS]->(o)
CREATE (s)-[:RELATED {name: fact.relation, text: fact.text, document_id: $id}]->(o)
"""

# Facts from documents that the reader may not see must not even lead the way.
_VISIBLE = """(size(d.access) = 0 OR any(role IN d.access WHERE role IN $roles))
  AND d.valid_from <= $day AND (d.valid_until = '' OR $day < d.valid_until)"""
_FIND_FACTS = f"""
CALL db.index.fulltext.queryRelationships('rag_fact', $words, {{limit: 20 * $limit}})
YIELD relationship, score
MATCH (d:RagDocument {{id: relationship.document_id}}) WHERE {_VISIBLE}
WITH relationship, score ORDER BY score DESC LIMIT $limit
UNWIND [startNode(relationship), endNode(relationship)] AS thing
WITH thing, max(score) AS best, collect(DISTINCT relationship.text) AS facts
RETURN thing.key AS key, best / COUNT {{ (thing)<-[:MENTIONS]-() }} AS score, facts
"""
_FOLLOW_LINKS = f"""
MATCH (a:RagEntity)-[r:RELATED]-(b:RagEntity) WHERE a.key IN $keys
MATCH (d:RagDocument {{id: r.document_id}}) WHERE {_VISIBLE}
RETURN DISTINCT a.key AS a, b.key AS b LIMIT $limit
"""
# The first result is the thing itself, so its score shows what a perfect match would get.
_FIND_SIMILAR_NAMES = """
UNWIND $names AS name
CALL (name) {
  CALL db.index.fulltext.queryNodes('rag_entity_name', name.words, {limit: $limit})
  YIELD node, score
  WITH collect({key: node.key, score: score}) AS found
  UNWIND found AS other
  WITH other WHERE other.score >= $similarity * found[0].score
  RETURN other.key AS key
}
RETURN name.key AS a, key AS b
"""
_FIND_MENTIONS = """
MATCH (c:RagChunk)-[:MENTIONS]->(e:RagEntity) WHERE e.key IN $keys
RETURN c {.*} AS chunk, collect(e.key) AS keys
"""


class FactExtractor(Protocol):
    @property
    def version(self) -> str:
        """Changes whenever the same chunks could give different facts."""
        ...

    def __call__(self, chunks: Sequence[Chunk]) -> list[Fact]: ...


@dataclass(frozen=True, slots=True)
class Neo4jSettings:
    uri: str = "bolt://127.0.0.1:7687"
    user: str = "neo4j"
    password: str = "agentic-rag"

    @classmethod
    def from_environment(cls) -> Self:
        """The server of `scripts/local_neo4j.py`, unless NEO4J_URI and the others say otherwise."""
        names = ("uri", "user", "password")
        given = {name: os.environ.get(f"NEO4J_{name.upper()}") for name in names}
        return cls(**{name: value for name, value in given.items() if value})


class Neo4jGraph(GraphIndex):
    def __init__(
        self,
        settings: Neo4jSettings,
        extract_facts: FactExtractor,
        *,
        hops: int = 2,
        seeds: int = 5,
        similarity: float = 0.65,
        chunks_per_call: int = 10,
        max_links: int = 5000,
    ) -> None:
        """The settings of a search.

        It starts from the `seeds` best matching facts and follows up to `hops` links, at most
        `max_links` in each step. Names count as the same thing from a `similarity` of 1 downwards.
        """
        self._settings = settings
        self._extract_facts = extract_facts
        self._hops = hops
        self._seeds = seeds
        self._similarity = similarity
        self._chunks_per_call = chunks_per_call
        self._max_links = max_links
        self._connected: Driver | None = None
        self._connecting = threading.Lock()
        # Two documents often mention the same thing, and Neo4j would stop one of the writers.
        self._writing = threading.Lock()

    @property
    def version(self) -> str:
        return f"neo4j-3|{self._extract_facts.version}"

    def fingerprints(self) -> dict[str, str]:
        rows = self._read("MATCH (d:RagDocument) RETURN d.id AS id, d.fingerprint AS fingerprint")
        return {row["id"]: row["fingerprint"] for row in rows}

    def replace(self, document_id: str, fingerprint: str, chunks: Sequence[Chunk]) -> None:
        facts = [
            fact
            for batch in batched(chunks, self._chunks_per_call)
            for fact in self._extract_facts(batch)
        ]
        rows = [_fact_row(fact) for fact in facts if _key(fact.subject) and _key(fact.object)]

        def write(transaction: ManagedTransaction) -> None:
            _remove(transaction, [document_id])
            properties = [chunk.to_row() | {"context": ""} for chunk in chunks]
            names = ("access", "valid_from", "valid_until")
            rules = {name: properties[0][name] for name in names} if properties else {}
            transaction.run(
                _ADD_DOCUMENT,
                id=document_id,
                fingerprint=fingerprint,
                chunks=properties,
                rules=rules,
            )
            transaction.run(_ADD_FACTS, id=document_id, facts=rows)
            transaction.run(_REMOVE_UNMENTIONED)

        self._write(write)

    def delete(self, document_ids: Sequence[str]) -> None:
        def write(transaction: ManagedTransaction) -> None:
            _remove(transaction, list(document_ids))
            transaction.run(_REMOVE_UNMENTIONED)

        if document_ids:
            self._write(write)

    def search(self, query: SearchQuery) -> list[SearchHit]:
        words = _search_text(query.text)
        if not words:
            return []
        reader = {"roles": sorted(query.reader.roles), "day": query.reader.day.isoformat()}
        found = self._read(_FIND_FACTS, words=words, limit=self._seeds, **reader)
        seeds = {row["key"]: row["score"] for row in found}
        links = self._links_around(seeds, reader)
        facts = sorted({fact for row in found for fact in row["facts"]})
        note(facts=facts, connections=len(links))
        things = {*seeds, *(key for link in links for key in link)}

        chunks: dict[str, Chunk] = {}
        for row in self._read(_FIND_MENTIONS, keys=sorted(things)):
            chunk = Chunk.from_row(row["chunk"])
            chunks[chunk.id] = chunk
            # The space keeps a chunk id from being mistaken for the name of a thing.
            links.update((f" {chunk.id}", key) for key in row["keys"])
        scores = rank_by_links(seeds, links)
        hits = [
            SearchHit(chunk, scores[f" {chunk.id}"])
            for chunk in chunks.values()
            if query.allows(chunk)
        ]
        return sorted(hits, key=lambda hit: (-hit.score, hit.chunk.id))[: query.limit]

    def close(self) -> None:
        if self._connected is not None:
            self._connected.close()

    def _links_around(
        self, seeds: dict[str, float], reader: dict[str, Any]
    ) -> set[tuple[str, str]]:
        links: set[tuple[str, str]] = set()
        known, border = set(seeds), set(seeds)
        for _ in range(self._hops):
            if not border:
                break
            keys = sorted(border)
            rows = self._read(_FOLLOW_LINKS, keys=keys, limit=self._max_links, **reader)
            # Documents do not always use the same name: "Amber" and "the Amber procedure".
            names = [{"key": key, "words": words} for key in keys if (words := _search_text(key))]
            rows += self._read(
                _FIND_SIMILAR_NAMES, names=names, limit=5, similarity=self._similarity
            )
            links.update((row["a"], row["b"]) for row in rows)
            border = {row["b"] for row in rows} - known
            known |= border
        return links

    def _read(self, cypher: str, **parameters: Any) -> list[dict[str, Any]]:
        with _explained(self._settings):
            records, _, _ = self._driver().execute_query(cypher, parameters, routing_="r")
        return [record.data() for record in records]

    def _write(self, work: Callable[[ManagedTransaction], None]) -> None:
        with _explained(self._settings), self._writing, self._driver().session() as session:
            session.execute_write(work)

    def _driver(self) -> Driver:
        """Connects on first use, so that building the application needs no server."""
        with self._connecting:
            if self._connected is None:
                login = (self._settings.user, self._settings.password)
                driver = GraphDatabase.driver(
                    self._settings.uri,
                    auth=login,
                    # An empty database does not know our labels yet, which is no problem.
                    notifications_disabled_classifications=["UNRECOGNIZED"],
                    connection_timeout=5,
                    max_transaction_retry_time=10,
                )
                try:
                    # Fails at once when there is no server. A query would retry for a while.
                    driver.verify_connectivity()
                    for statement in _SCHEMA:
                        driver.execute_query(statement)
                    driver.execute_query("CALL db.awaitIndexes(60)")
                except BaseException:
                    driver.close()
                    raise
                self._connected = driver
            return self._connected


@contextmanager
def _explained(settings: Neo4jSettings) -> Iterator[None]:
    try:
        yield
    except AuthError as error:
        raise GraphUnavailableError(
            f"Neo4j at {settings.uri} refused the login. Check NEO4J_USER and NEO4J_PASSWORD."
        ) from error
    except ServiceUnavailable as error:
        raise GraphUnavailableError(
            f"No Neo4j at {settings.uri}. Run `uv run python scripts/local_neo4j.py start`, "
            "or set NEO4J_URI to another server."
        ) from error


def _remove(transaction: ManagedTransaction, document_ids: list[str]) -> None:
    transaction.run(_REMOVE_FACTS, ids=document_ids)
    transaction.run(_REMOVE_DOCUMENTS, ids=document_ids)


def _fact_row(fact: Fact) -> dict[str, str]:
    return {
        "chunk_id": fact.chunk_id,
        "subject": fact.subject,
        "subject_key": _key(fact.subject),
        "relation": fact.relation,
        "object": fact.object,
        "object_key": _key(fact.object),
        "text": f"{fact.subject} {fact.relation} {fact.object}",
    }


def _search_text(text: str) -> str:
    """Quotes every word, because `:` in a time such as 14:00 is part of the search language."""
    return " ".join(f'"{word}"' for word in tokenize(text))


def _key(name: str) -> str:
    """What makes two names the same thing: `The winter lead` and `Winter Lead`."""
    return re.sub(r"^(the|a|an) ", "", " ".join(name.casefold().split()))
