"""Shared test helpers. No test in this folder needs the network, except those marked `live`
and the browser tests when they run with `--real-claude`."""

from __future__ import annotations

import re
import shutil
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import dspy
import pytest
from dspy.lm15 import Message, Request, Response, TextPart, Usage, response_to_events

from agentic_rag import application
from agentic_rag.domain import Chunk
from agentic_rag.llm import CallLedger, Effort
from agentic_rag.retrieval import KeywordRetriever
from replies import wanted_fields, write_reply

DATA = Path(__file__).parents[1] / "data"

type Reply = dict[str, Any] | Callable[[str], dict[str, Any]]


class FakeModel:
    """Stands in for Claude. Replies depend on which output fields the prompt asks for.

    Scripts are keyed by the first output field of a step, such as `answer`. A list of replies
    is used up one by one, and its last entry is repeated.
    """

    def __init__(self) -> None:
        self.replies: dict[str, list[Reply]] = {}
        self.prompts: list[tuple[str, str]] = []

    def on(self, field: str, *replies: Reply) -> FakeModel:
        self.replies[field] = list(replies)
        return self

    def prompts_for(self, field: str) -> list[str]:
        return [prompt for name, prompt in self.prompts if name == field]

    def complete(self, request: Request) -> Response:
        prompt = "\n".join(
            part.text
            for message in request.messages
            for part in message.parts
            if isinstance(part, TextPart)
        )
        fields, as_json = wanted_fields(request.messages[-1].parts[-1].text)
        key = next((field for field in fields if field in self.replies), None)
        assert key is not None, f"No reply scripted for a step with the outputs {fields}"
        self.prompts.append((key, prompt))
        script = self.replies[key]
        reply = script.pop(0) if len(script) > 1 else script[0]
        values = reply(prompt) if callable(reply) else reply
        # Fields that a test does not care about, such as the reasoning, get a filler text.
        values = {field: values.get(field, "...") for field in fields}
        return Response(
            id=None,
            model="fake",
            message=Message.assistant(write_reply(values, as_json=as_json)),
            finish_reason="stop",
            usage=Usage(input_tokens=1, output_tokens=1),
        )

    def stream(self, request: Request) -> Iterator[Any]:
        return iter(response_to_events(self.complete(request)))


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--real-claude",
        action="store_true",
        help="Run the e2e tests with the real Claude Code. Uses your plan, about 25 calls.",
    )


def echo_question(prompt: str) -> dict[str, Any]:
    """The reply of a question parser that changes nothing."""
    question = re.findall(r"<question>\n(.*?)\n</question>", prompt, re.DOTALL)[-1]
    return {"standalone_question": question, "separate_questions": [question]}


@pytest.fixture
def model() -> Iterator[FakeModel]:
    """The default model for the duration of one test."""
    fake = FakeModel().on("standalone_question", echo_question)
    lm = dspy.LM("fake/model", engine=fake, cache=False, num_retries=0)
    with dspy.context(lm=lm, adapter=dspy.XMLAdapter()):
        yield fake


def make_chunk(document_id: str, text: str, number: int = 0, section: str = "") -> Chunk:
    title = document_id.replace("-", " ").title()
    return Chunk(f"{document_id}#{number}", document_id, title, section, text)


@pytest.fixture
def chunks() -> list[Chunk]:
    return [
        make_chunk("bridges", "The north bridge may only be closed by the harbour master."),
        make_chunk("bridges", "The south bridge is painted blue.", number=1),
        make_chunk("people", "The harbour master is Mara Lind."),
        make_chunk("ferries", "The ferry leaves at 08:30 and costs 4 coins."),
    ]


@pytest.fixture
def retriever(chunks: list[Chunk]) -> KeywordRetriever:
    return KeywordRetriever(chunks)


@pytest.fixture
def fake(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeModel:
    """A copy of the project data and a fake model instead of Claude Code."""
    shutil.copytree(DATA / "handbook", tmp_path / "data/handbook")
    shutil.copy(DATA / "questions.json", tmp_path / "data")
    monkeypatch.chdir(tmp_path)
    fake = FakeModel().on("standalone_question", echo_question)
    fake.on("answer", {"answer": "At least 1.2 metres [1].", "answered": True})

    class FakeModels:
        def __init__(self, model: str) -> None:
            self.ledger = CallLedger()

        def at(self, effort: Effort) -> dspy.LM:
            return dspy.LM("fake/model", engine=fake, cache=False)

    monkeypatch.setattr(application, "LanguageModels", FakeModels)
    return fake
