"""Both rerankers do the same job, so the same tests run against both.

One fake scorer decides what is helpful. Claude's reranker gets its opinion as a reply of the fake
model, and the cross-encoder gets it from a stand-in for `fastembed`.
"""

from __future__ import annotations

import copy
import logging
import re
import sys
import threading
import time
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from typer.testing import CliRunner

from agentic_rag.application import Application, WorkflowName
from agentic_rag.cli import app
from agentic_rag.domain import SearchHit
from agentic_rag.retrieval import Retriever, SearchQuery
from agentic_rag.settings import RerankerName, Settings
from agentic_rag.steps import (
    CrossEncoderReranker,
    Reranker,
    RerankerUnavailableError,
    RerankPassages,
    Search,
)
from conftest import FakeModel, make_chunk

QUERY = SearchQuery("Which one is worth the most?", limit=3)


class FakeScorer:
    """Reads the helpfulness of a passage from its text: "worth 7" scores 7."""

    def __init__(self) -> None:
        self.calls = 0
        self.broken = False

    def __call__(self, question: str, passages: Sequence[str]) -> list[float]:
        self.calls += 1
        if self.broken:
            raise TimeoutError("No luck")
        return [self._worth(passage) for passage in passages]

    def ranking(self, prompt: str) -> dict[str, Any]:
        """The same opinion as a reply of the model, which counts from 1."""
        passages = re.findall(r"^\[\d+\] .*?(?=\n\n|\Z)", prompt, re.DOTALL | re.MULTILINE)
        scores = self(prompt, passages)
        return {"ranking": sorted(range(1, len(scores) + 1), key=lambda n: -scores[n - 1])}

    @staticmethod
    def _worth(passage: str) -> float:
        found = re.search(r"worth (\d+)", passage)
        return float(found[1]) if found else 0.0


class FixedRetriever(Retriever):
    """Always finds the same passages in the same order."""

    def __init__(self, worth: Sequence[int]) -> None:
        self.chunks = [make_chunk("things", f"It is worth {w}.", n) for n, w in enumerate(worth)]

    def search(self, query: SearchQuery) -> list[SearchHit]:
        return [SearchHit(chunk, 1.0) for chunk in self.chunks[: query.limit]]


@pytest.fixture
def scorer() -> FakeScorer:
    return FakeScorer()


@pytest.fixture
def fastembed(monkeypatch: pytest.MonkeyPatch, scorer: FakeScorer) -> list[tuple[str, str]]:
    """Takes the place of the real package. Returns the models that were loaded."""
    loaded: list[tuple[str, str]] = []

    class TextCrossEncoder:
        def __init__(self, model_name: str, cache_dir: str) -> None:
            loaded.append((model_name, cache_dir))

        def rerank(self, query: str, documents: Iterable[str]) -> Iterator[float]:
            yield from scorer(query, list(documents))

    module = ModuleType("fastembed.rerank.cross_encoder")
    module.TextCrossEncoder = TextCrossEncoder  # type: ignore[attr-defined]
    for name in ("fastembed", "fastembed.rerank"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return loaded


@pytest.fixture(params=list(RerankerName))
def name(
    request: pytest.FixtureRequest, scorer: FakeScorer, fastembed: list[tuple[str, str]]
) -> RerankerName:
    """Each test that uses this, or `reranker`, runs once per reranker."""
    return RerankerName(request.param)


@pytest.fixture
def reranker(name: RerankerName, model: FakeModel, scorer: FakeScorer) -> Reranker:
    model.on("ranking", scorer.ranking)
    if name == RerankerName.CLAUDE:
        return RerankPassages()
    return CrossEncoderReranker.from_fastembed("any/model", Path("anywhere"))


def worths(hits: Sequence[SearchHit]) -> list[int]:
    return [int(FakeScorer._worth(hit.chunk.text)) for hit in hits]


def test_the_most_helpful_passages_come_first(reranker: Reranker) -> None:
    search = Search(FixedRetriever([1, 5, 2, 9]), reranker)
    assert worths(search(query=QUERY)) == [9, 5, 2]


def test_more_passages_are_considered_than_returned(reranker: Reranker, scorer: FakeScorer) -> None:
    """Otherwise reranking could never bring in a passage that the search ranked too low."""
    search = Search(FixedRetriever([*range(11, 0, -1), 50, 99]), reranker, candidates=12)
    assert worths(search(query=QUERY)) == [50, 11, 10]
    assert scorer.calls == 1


def test_equal_passages_keep_their_order(reranker: Reranker) -> None:
    retriever = FixedRetriever([4, 4, 4])
    for name, chunk in zip(("Ada", "Bo", "Cy"), retriever.chunks, strict=True):
        object.__setattr__(chunk, "text", f"{chunk.text} Ask {name}.")  # Or they would be copies.
    hits = Search(retriever, reranker)(query=QUERY)
    assert [hit.chunk for hit in hits] == retriever.chunks


@pytest.mark.parametrize("worth", [[], [3]])
def test_there_is_nothing_to_order(
    reranker: Reranker, scorer: FakeScorer, worth: list[int]
) -> None:
    assert worths(Search(FixedRetriever(worth), reranker)(query=QUERY)) == worth
    assert scorer.calls == 0


def test_a_failure_keeps_the_original_order(
    reranker: Reranker, scorer: FakeScorer, caplog: pytest.LogCaptureFixture
) -> None:
    scorer.broken = True
    with caplog.at_level(logging.WARNING):
        assert worths(Search(FixedRetriever([1, 5, 2]), reranker)(query=QUERY)) == [1, 5, 2]
    assert "Reranking failed" in caplog.text


def test_a_strict_search_reports_the_failure(reranker: Reranker, scorer: FakeScorer) -> None:
    scorer.broken = True
    with pytest.raises(Exception, match="No luck"):  # DSPy wraps it in an error of its own.
        Search(FixedRetriever([1, 5, 2]), reranker, strict=True)(query=QUERY)


def test_a_copied_program_reranks_too(reranker: Reranker) -> None:
    search = Search(FixedRetriever([1, 5]), reranker)
    for copied in (copy.deepcopy(search), search.deepcopy()):
        assert worths(copied(query=QUERY)) == [5, 1]


def test_it_can_be_chosen_by_name(name: RerankerName, fake: FakeModel, scorer: FakeScorer) -> None:
    fake.on("ranking", scorer.ranking)
    _ingest_worths(range(1, 9))
    application = Application(Settings(rerank=name, results_per_search=2))
    application.connect()
    answer = application.assistant(WorkflowName.STANDARD).ask("Which thing is worth the most?")
    assert answer.citations[0].document_id == "thing-8"
    assert scorer.calls == 1


def test_the_search_can_be_scored_with_it(
    name: RerankerName, fake: FakeModel, scorer: FakeScorer
) -> None:
    fake.on("ranking", scorer.ranking)
    _ingest_worths(range(1, 9))
    Path("data/questions.json").write_text(
        '[{"id": "most", "question": "Which thing is worth the most?", "kind": "single",'
        ' "answer": "8", "sources": ["thing-8"], "facts": ["8"]}]'
    )
    arguments = ["evaluate-retrieval", "--limit", "1"]
    assert re.search(r"single +0\.00 +0\.00", _run(*arguments))
    assert re.search(r"single +1\.00 +1\.00", _run(*arguments, "--rerank", name))
    scorer.broken = True
    broken = CliRunner().invoke(app, [*arguments, "--rerank", name])
    assert broken.exit_code != 0
    assert "recall" not in broken.output


def test_prompts_saved_without_a_reranker_can_be_used_with_one(
    name: RerankerName, fake: FakeModel, scorer: FakeScorer, tmp_path: Path
) -> None:
    fake.on("ranking", scorer.ranking)
    _run("ingest")
    file = tmp_path / "pirate.json"
    plain = Application().workflow(WorkflowName.STANDARD)
    writer = plain.write_answer.predict
    writer.signature = writer.signature.with_instructions("Answer like a pirate.")
    plain.save(file)

    loaded = Application(Settings(rerank=name)).workflow(WorkflowName.STANDARD, file)
    assert loaded.write_answer.predict.signature.instructions == "Answer like a pirate."
    _run("ask", "How thick is the ice?", "-w", "standard", "-p", str(file), "--rerank", name)
    assert scorer.calls == 1
    with pytest.raises(KeyError):
        Application(Settings(rerank=name)).workflow(WorkflowName.MULTI_HOP, file)


def _ingest_worths(worth: Iterable[int]) -> None:
    """The first one is the best match for the search, the last one is worth the most."""
    folder = Path("data/handbook")
    for old in folder.glob("*.md"):
        old.unlink()
    for number in worth:
        words = "Which thing is worth the most? " * (9 - number)
        (folder / f"thing-{number}.md").write_text(
            f"# Thing {number}\n\n{words}It is worth {number}.\n"
        )
    _run("ingest")


def _run(*arguments: str) -> str:
    result = CliRunner().invoke(app, arguments)
    assert result.exit_code == 0, result.output
    return result.output


# What only one of them does.


def test_odd_replies_of_the_model_are_repaired(model: FakeModel) -> None:
    model.on("ranking", {"ranking": [3, 3, 99]})
    assert worths(Search(FixedRetriever([1, 5, 2]), RerankPassages())(query=QUERY)) == [2, 1, 5]


def test_nothing_is_reranked_by_default(fake: FakeModel, fastembed: list[tuple[str, str]]) -> None:
    _run("ingest")
    _run("evaluate-retrieval")
    _run("ask", "How thick must the ice runway be?", "-w", "standard")
    assert Application().search().reranker is None
    assert fake.prompts_for("ranking") == []
    assert fastembed == []


def test_the_model_is_loaded_once_on_first_use(
    fake: FakeModel, fastembed: list[tuple[str, str]]
) -> None:
    _run("ingest")
    settings = Settings(rerank=RerankerName.CROSS_ENCODER)
    application = Application(settings)
    searches = [application.search() for _ in WorkflowName]
    searches += [copy.deepcopy(search) for search in searches]
    assert fastembed == []

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda search: search(query=QUERY), searches))
    assert fastembed == [(settings.cross_encoder, str(settings.local_models))]


def test_passages_are_scored_with_their_headings() -> None:
    seen: list[str] = []

    def score(question: str, passages: Sequence[str]) -> list[float]:
        seen.extend([question, *passages])
        return [0.0] * len(passages)

    hits = [SearchHit(make_chunk("fire-drill", "Walk.", section="Alarm"), 1.0)]
    CrossEncoderReranker(lambda: score)("Where?", hits)
    assert seen == ["Where?", "Fire Drill > Alarm\nWalk."]


def test_a_failed_download_is_tried_once() -> None:
    attempts: list[float] = []

    def load() -> FakeScorer:
        attempts.append(time.monotonic())
        raise OSError("No network")

    reranker = CrossEncoderReranker(load)
    hits = FixedRetriever([1, 2]).search(QUERY)
    for _ in range(3):
        with pytest.raises(RerankerUnavailableError, match=r"could not be loaded: No network"):
            reranker("q", hits)
    assert len(attempts) == 1
    assert worths(Search(FixedRetriever([1, 2]), reranker)(query=QUERY)) == [1, 2]


@pytest.mark.parametrize("command", [["ask", "Why?"], ["evaluate-retrieval"], ["evaluate"]])
def test_a_missing_package_is_explained(
    fake: FakeModel, monkeypatch: pytest.MonkeyPatch, command: list[str]
) -> None:
    _run("ingest")
    for module in [key for key in sys.modules if key.split(".")[0] == "fastembed"]:
        monkeypatch.delitem(sys.modules, module)
    monkeypatch.setitem(sys.modules, "fastembed", None)
    result = CliRunner().invoke(app, [*command, "--rerank", "cross-encoder"])
    assert result.exit_code == 1
    assert "uv sync --extra cross-encoder" in result.output
    assert fake.prompts == []


@pytest.mark.cross_encoder
def test_the_real_cross_encoder() -> None:
    """Downloads 80 MB the first time. Several threads use the model at once, as evaluations do."""
    pytest.importorskip("fastembed", reason="needs `uv sync --extra cross-encoder`")
    settings = Settings()
    reranker = CrossEncoderReranker.from_fastembed(settings.cross_encoder, settings.local_models)
    texts = ["The kitchen opens at seven.", "The doctor is Hana Kovar.", "Snow is taken outside."]
    hits = [SearchHit(make_chunk("notes", text, n), 1.0) for n, text in enumerate(texts)]
    questions = {"When can I eat breakfast?": 0, "Who is the physician?": 1, "Where is snow?": 2}
    barrier = threading.Barrier(6)

    def best(question: str) -> int:
        barrier.wait()
        return reranker(question, hits)[0]

    with ThreadPoolExecutor(6) as pool:
        assert list(pool.map(best, [*questions, *questions])) == [*questions.values()] * 2
