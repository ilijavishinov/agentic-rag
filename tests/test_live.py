"""Real requests to Claude Sonnet. Run with `uv run pytest -m live`. About ten calls."""

import asyncio
from pathlib import Path

import pytest

from agentic_rag.application import Application, WorkflowName
from agentic_rag.assistant import Event, Finished, Token
from agentic_rag.llm import LanguageModels
from agentic_rag.settings import Settings

pytestmark = pytest.mark.live
DATA = Path(__file__).parents[1] / "data"


@pytest.fixture
def live_application(tmp_path: Path) -> Application:
    settings = Settings(
        documents=DATA / "handbook",
        index=tmp_path / "index.db",
        traces=tmp_path / "traces.db",
    )
    application = Application(settings, models=LanguageModels(settings.model, cache=False))
    application.connect()
    application.ingestion().run()
    return application


@pytest.mark.parametrize("name", [WorkflowName.MULTI_HOP, WorkflowName.AGENT])
def test_two_hops_lead_from_a_role_to_a_name(
    live_application: Application, name: WorkflowName
) -> None:
    question = "What is the name of the person who must allow someone to open an engine block?"
    answer = live_application.assistant(name).ask(question)
    assert "Ilse Marten" in answer.text
    assert {"generators", "station-roles"} <= {c.document_id for c in answer.citations}


def test_answers_are_streamed(live_application: Application) -> None:
    assistant = live_application.assistant(WorkflowName.STANDARD)

    async def collect() -> list[Event]:
        return [event async for event in assistant.stream("How thick must the ice runway be?")]

    events = asyncio.run(collect())
    assert sum(isinstance(event, Token) for event in events) > 1
    assert isinstance(events[-1], Finished)
    assert "1.2" in events[-1].answer.text
