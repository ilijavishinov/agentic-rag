import logging

import dspy
import pytest

from agentic_rag.domain import Chunk, SearchHit, Turn
from agentic_rag.retrieval import KeywordRetriever, SearchQuery
from agentic_rag.steps import (
    ParseQuestion,
    PickDocuments,
    PlanSearches,
    RerankPassages,
    Search,
    StepSettings,
    WriteAnswer,
)
from conftest import FakeModel


def test_parsing_uses_the_conversation(model: FakeModel) -> None:
    model.on(
        "standalone_question",
        {"standalone_question": "Who is Mara?", "separate_questions": [" Who is Mara? ", ""]},
    )
    parsed = ParseQuestion()(question="Who is she?", history=[Turn("Who leads?", "Mara Lind.")])
    assert parsed.text == "Who is Mara?"
    assert parsed.parts == ("Who is Mara?",)
    assert "Assistant: Mara Lind." in model.prompts_for("standalone_question")[0]


def test_parsing_falls_back_to_the_original_question(model: FakeModel) -> None:
    model.on("standalone_question", {"standalone_question": "", "separate_questions": []})
    assert ParseQuestion()(question="Why?").parts == ("Why?",)


def test_reranking_changes_the_order_and_survives_odd_replies(
    model: FakeModel, retriever: KeywordRetriever
) -> None:
    query = SearchQuery("harbour master bridge", limit=3)
    plain = [hit.chunk.id for hit in retriever.search(query)]
    model.on("ranking", {"ranking": [3, 3, 99]})
    search = Search(retriever, RerankPassages())
    reranked = [hit.chunk.id for hit in search(query=query)]
    assert reranked == [plain[2], plain[0], plain[1]]


def test_a_failing_reranker_does_not_break_the_search(
    retriever: KeywordRetriever, caplog: pytest.LogCaptureFixture
) -> None:
    def broken(question: str, hits: list[SearchHit]) -> list[int]:
        raise TimeoutError

    query = SearchQuery("harbour master bridge", limit=2)
    with caplog.at_level(logging.WARNING):
        assert Search(retriever, broken)(query=query) == retriever.search(query)
    assert "Reranking failed" in caplog.text


def test_planning_skips_repeated_searches(model: FakeModel) -> None:
    searches = [
        {"query": "Harbour Master", "required_words": []},
        {"query": "north bridge", "required_words": ["bridge"]},
    ]
    model.on("searches", {"searches": searches})
    planned = PlanSearches(StepSettings(adapter=dspy.JSONAdapter()))(
        question="q",
        titles=["Bridges"],
        passages="",
        missing="",
        previous_searches=["harbour master"],
    )
    assert [search.query for search in planned] == ["north bridge"]
    assert planned[0].required_words == ["bridge"]


def test_picking_drops_unknown_documents(model: FakeModel, chunks: list[Chunk]) -> None:
    model.on("document_ids", {"document_ids": ["people", "invented", "people", "bridges"]})
    hits = [SearchHit(chunk, 1.0) for chunk in chunks]
    assert PickDocuments()(question="q", hits=hits) == ["people", "bridges"]


def test_a_step_can_use_its_own_model_and_format(model: FakeModel) -> None:
    other = FakeModel().on("answer", {"answer": "from the other model", "answered": True})
    lm = dspy.LM("fake/other", engine=other, cache=False)
    step = WriteAnswer(StepSettings(lm=lm, adapter=dspy.JSONAdapter()))
    assert step(question="q", passages="p").answer == "from the other model"
    assert model.prompts == []
    assert "JSON object" in other.prompts[0][1]
