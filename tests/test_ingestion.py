import sqlite3
from collections.abc import Sequence
from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest

from agentic_rag.domain import Chunk, Document
from agentic_rag.ingestion import (
    HeadingChunker,
    IngestionPipeline,
    MarkdownFolder,
    MassDeletionError,
)
from agentic_rag.ingestion.versions import with_validity
from agentic_rag.retrieval import HashingEmbedder, KnowledgeStore
from agentic_rag.retrieval.embeddings import Vectors


class CountingEmbedder(HashingEmbedder):
    def __init__(self) -> None:
        super().__init__(dimensions=64)
        self.embedded = 0

    def embed(self, texts: Sequence[str]) -> Vectors:
        self.embedded += len(texts)
        return super().embed(texts)


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    for name in "abcdef":
        (tmp_path / f"{name}.md").write_text(f"# Title {name}\n\nText of {name}.")
    return tmp_path


@pytest.fixture
def store() -> KnowledgeStore:
    return KnowledgeStore()


@pytest.fixture
def embedder() -> CountingEmbedder:
    return CountingEmbedder()


@pytest.fixture
def pipeline(folder: Path, store: KnowledgeStore, embedder: CountingEmbedder) -> IngestionPipeline:
    return IngestionPipeline(MarkdownFolder(folder), HeadingChunker(), embedder, store)


def test_only_changes_are_processed(
    pipeline: IngestionPipeline, folder: Path, store: KnowledgeStore, embedder: CountingEmbedder
) -> None:
    assert len(pipeline.run().added) == 6
    assert pipeline.run().unchanged == 6
    assert embedder.embedded == 6

    (folder / "a.md").write_text("# Title a\n\nNew text.")
    (folder / "b.md").unlink()
    (folder / "g.md").write_text("# Title g\n\nText of g.")
    report = pipeline.run()

    assert (report.added, report.updated, report.deleted) == (("g",), ("a",), ("b",))
    assert report.unchanged == 4
    assert embedder.embedded == 8
    chunks, vectors = store.load()
    assert {chunk.document_id for chunk in chunks} == set("acdefg")
    assert len(vectors) == 6
    assert any(chunk.text == "New text." for chunk in chunks)


def test_a_different_chunker_rebuilds_everything(
    pipeline: IngestionPipeline, folder: Path, store: KnowledgeStore, embedder: CountingEmbedder
) -> None:
    pipeline.run()
    changed = IngestionPipeline(MarkdownFolder(folder), HeadingChunker(50), embedder, store)
    assert len(changed.run().updated) == 6


def test_mass_deletion_stops_before_anything_is_written(
    pipeline: IngestionPipeline, folder: Path, store: KnowledgeStore
) -> None:
    pipeline.run()
    for name in "abc":
        (folder / f"{name}.md").unlink()
    (folder / "new.md").write_text("# New\n\nText.")

    with pytest.raises(MassDeletionError, match="3 of 6"):
        pipeline.run()
    assert set(store.fingerprints()) == set("abcdef")

    assert len(pipeline.run(allow_mass_deletion=True).deleted) == 3


def test_the_index_survives_a_restart(tmp_path: Path, folder: Path) -> None:
    path = tmp_path / "index" / "store.db"
    first = KnowledgeStore(path)
    embedder = HashingEmbedder(64)
    IngestionPipeline(MarkdownFolder(folder), HeadingChunker(), embedder, first).run()
    expected, vectors = first.load()
    first.close()

    chunks, loaded = KnowledgeStore(path).load()
    assert chunks == expected
    assert (loaded == vectors).all()


def write(folder: Path, name: str, top: str, text: str = "# Title\n\nText.") -> None:
    (folder / f"{name}.md").write_text(f"---\n{top}\n---\n{text}")


def test_the_block_at_the_top_is_read_and_not_indexed(tmp_path: Path) -> None:
    write(tmp_path, "new", "effective: 2025-11-01\nreplaces: old\naccess: medical, leads")
    (document,) = MarkdownFolder(tmp_path).load()
    assert document.title == "Title"
    assert document.access == ("medical", "leads")
    assert document.valid_from == date(2025, 11, 1)
    assert document.replaces == "old"
    assert "effective" not in document.text


@pytest.mark.parametrize("top", ["acces: medical", "access:", "effective: soon"])
def test_a_mistake_at_the_top_is_an_error(tmp_path: Path, top: str) -> None:
    """A misspelled `access` must never make a restricted document public."""
    write(tmp_path, "secret", top)
    with pytest.raises(ValueError):
        MarkdownFolder(tmp_path).load()


def test_a_new_version_ends_the_old_one() -> None:
    first = Document("a-1", "A", "x", valid_from=date(2023, 1, 1))
    second = Document("a-2", "A", "x", valid_from=date(2024, 1, 1), replaces="a-1")
    third = Document("a-3", "A", "x", valid_from=date(2030, 1, 1), replaces="a-2")
    ends = {document.id: document.valid_until for document in with_validity([third, first, second])}
    assert ends == {"a-1": date(2024, 1, 1), "a-2": date(2030, 1, 1), "a-3": None}
    with pytest.raises(ValueError, match="effective"):
        with_validity([first, replace(second, valid_from=None)])


def test_a_change_of_the_rules_alone_updates_the_chunks(
    pipeline: IngestionPipeline, folder: Path, store: KnowledgeStore
) -> None:
    pipeline.run()
    write(folder, "a", "access: medical", (folder / "a.md").read_text())
    assert pipeline.run().updated == ("a",)
    access = {chunk.document_id: chunk.access for chunk in store.load()[0]}
    assert access["a"] == ("medical",) and access["b"] == ()

    # A successor changes the document before it, although nobody touched that file.
    write(folder, "c2", "effective: 2025-01-01\nreplaces: c")
    report = pipeline.run()
    assert (report.added, report.updated) == (("c2",), ("c",))


def test_the_store_knows_which_embedder_was_used(
    pipeline: IngestionPipeline, folder: Path, store: KnowledgeStore, embedder: CountingEmbedder
) -> None:
    pipeline.run()
    assert store.embeddings() == {embedder.version}
    other = HashingEmbedder(32)
    IngestionPipeline(MarkdownFolder(folder), HeadingChunker(), other, store).run()
    assert store.embeddings() == {other.version}


def test_an_index_with_an_older_layout_is_rebuilt(tmp_path: Path) -> None:
    path = tmp_path / "old.db"
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE documents (id TEXT, title TEXT, fingerprint TEXT)")
        connection.execute("INSERT INTO documents VALUES ('a', 'A', 'f')")
    assert KnowledgeStore(path).fingerprints() == {}


class Describer:
    version = "describer-1"

    def __init__(self) -> None:
        self.documents: list[str] = []

    def __call__(self, document: Document, chunks: Sequence[Chunk]) -> list[str]:
        if document.id == "f" and "f" not in self.documents:
            self.documents.append("f")
            raise RuntimeError("No luck")
        self.documents.append(document.id)
        return [f"About {document.id}" for _ in chunks]


def test_descriptions_are_searched_but_paid_for_only_once(
    folder: Path, store: KnowledgeStore, embedder: CountingEmbedder
) -> None:
    describe = Describer()
    pipeline = IngestionPipeline(
        MarkdownFolder(folder), HeadingChunker(), embedder, store, describe=describe, threads=1
    )
    with pytest.raises(RuntimeError, match="No luck"):
        pipeline.run()
    assert len(store.fingerprints()) == 5  # What was finished before the failure is kept.
    assert pipeline.run().added == ("f",)
    assert pipeline.run().unchanged == 6
    assert sorted(describe.documents) == ["a", "b", "c", "d", "e", "f", "f"]

    chunk = next(chunk for chunk in store.load()[0] if chunk.document_id == "a")
    assert chunk.context == "About a"
    assert "About a" in chunk.searchable_text
    assert "About a" not in chunk.text
