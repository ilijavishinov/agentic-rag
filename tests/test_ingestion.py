from collections.abc import Sequence
from pathlib import Path

import pytest

from agentic_rag.ingestion import (
    HeadingChunker,
    IngestionPipeline,
    MarkdownFolder,
    MassDeletionError,
)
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
