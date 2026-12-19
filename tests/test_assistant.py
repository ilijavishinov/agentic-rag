import asyncio

from agentic_rag.assistant import Assistant, Event, Finished, Progress, Token
from agentic_rag.retrieval import KeywordRetriever
from agentic_rag.steps import ParseQuestion, Search, WriteAnswer
from agentic_rag.workflows import StandardWorkflow
from conftest import FakeModel


def test_streaming_shows_progress_then_tokens_then_the_checked_answer(
    model: FakeModel, retriever: KeywordRetriever
) -> None:
    model.on("answer", {"answer": "The ferry costs 4 coins [1][8].", "answered": True})
    assistant = Assistant(StandardWorkflow(ParseQuestion(), Search(retriever), WriteAnswer()))

    async def collect() -> list[Event]:
        return [event async for event in assistant.stream("What does the ferry cost?")]

    events = asyncio.run(collect())
    assert [event.message for event in events if isinstance(event, Progress)] == [
        "Reading the question",
        "Searching: What does the ferry cost?",
        "Writing the answer",
    ]
    tokens = "".join(event.text for event in events if isinstance(event, Token))
    assert tokens == "The ferry costs 4 coins [1][8]."
    assert isinstance(events[-1], Finished)
    assert events[-1].answer.text == "The ferry costs 4 coins [1]."
    assert events[-1].answer == assistant.ask("What does the ferry cost?")
