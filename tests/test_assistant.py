import asyncio
import threading
from threading import Event as Signal
from typing import Any

import pytest

from agentic_rag.assistant import Assistant, Event, Finished, Progress, Token
from agentic_rag.retrieval import KeywordRetriever
from agentic_rag.steps import ParseQuestion, Search, WriteAnswer
from agentic_rag.stopping import stop_requested
from agentic_rag.workflows import StandardWorkflow
from conftest import FakeModel, echo_question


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


def test_closing_the_stream_stops_the_run(model: FakeModel, retriever: KeywordRetriever) -> None:
    threads = set(threading.enumerate())
    closed = Signal()
    seen: list[bool] = []

    def wait_until_closed(prompt: str) -> dict[str, Any]:
        seen.append(stop_requested())
        closed.wait(timeout=5)
        seen.append(stop_requested())
        return echo_question(prompt)

    model.on("standalone_question", wait_until_closed).on("answer", {"answer": "x"})
    assistant = Assistant(StandardWorkflow(ParseQuestion(), Search(retriever), WriteAnswer()))

    async def leave_early() -> None:
        stream = assistant.stream("What does the ferry cost?")
        assert isinstance(await anext(stream), Progress)
        while not seen:
            await asyncio.sleep(0.01)
        asyncio.get_running_loop().call_later(0.1, closed.set)
        await stream.aclose()

    asyncio.run(leave_early())
    assert seen == [False, True]
    for thread in set(threading.enumerate()) - threads:
        thread.join(timeout=5)
        assert not thread.is_alive()  # A stuck thread would keep Python from exiting.


def test_a_failure_reaches_the_reader(model: FakeModel, retriever: KeywordRetriever) -> None:
    def fail(prompt: str) -> dict[str, Any]:
        raise RuntimeError("No luck")

    model.on("standalone_question", fail)
    assistant = Assistant(StandardWorkflow(ParseQuestion(), Search(retriever), WriteAnswer()))

    async def read_all() -> None:
        async for _ in assistant.stream("What does the ferry cost?"):
            pass

    with pytest.raises(Exception, match="No luck"):
        asyncio.run(read_all())
