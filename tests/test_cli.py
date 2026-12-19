import shutil
from pathlib import Path

import dspy
import pytest
from typer.testing import CliRunner

from agentic_rag import application
from agentic_rag.cli import app
from agentic_rag.llm import CallLedger, Effort
from conftest import FakeModel, echo_question

DATA = Path(__file__).parents[1] / "data"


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


def run(*arguments: str) -> str:
    result = CliRunner().invoke(app, arguments)
    assert result.exit_code == 0, result.output
    return result.output


def test_ingest_and_search(fake: FakeModel) -> None:
    assert "16 added" in run("ingest")
    assert "16 unchanged" in run("ingest")
    assert "Supply Flights > Runway" in run("search", "ice runway thickness", "--limit", "1")
    assert "multi_hop" in run("evaluate-retrieval")
    assert fake.prompts == []


def test_mass_deletion_ends_with_an_error(fake: FakeModel) -> None:
    run("ingest")
    shutil.rmtree("data/handbook")
    Path("data/handbook").mkdir()
    result = CliRunner().invoke(app, ["ingest"])
    assert result.exit_code == 1
    assert "16 of 16" in result.output
    assert "16 deleted" in run("ingest", "--allow-mass-deletion")


def test_ask_streams_an_answer_with_sources(fake: FakeModel) -> None:
    run("ingest")
    output = run("ask", "How thick must the ice runway be?", "-w", "standard")
    assert "At least 1.2 metres [1]." in output
    assert "[1] Supply Flights > Runway" in output


def test_chat_remembers_earlier_turns(fake: FakeModel) -> None:
    run("ingest")
    typed = "How thick must the ice runway be?\nWho measures it?\n\n"
    result = CliRunner().invoke(app, ["chat", "-w", "standard"], input=typed)
    assert result.exit_code == 0, result.output
    first, second = fake.prompts_for("standalone_question")
    assert "(none)" in first
    assert "Assistant: At least 1.2 metres [1]." in second


def test_optimize_then_inspect_then_evaluate(fake: FakeModel) -> None:
    run("ingest")
    assert "Saved" in run("optimize", "-w", "standard", "-o", "bootstrap")
    saved = "prompts/standard-bootstrap.json"
    assert "write_answer.predict" in run("prompts", "-w", "standard", saved)
    output = run("evaluate", "-w", "standard", "-p", saved, "--kind", "single")
    assert "2.0 model calls per question" in output
