import re
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from agentic_rag.application import Application, EmbedderChangedError
from agentic_rag.cli import app
from agentic_rag.retrieval import HashingEmbedder
from conftest import FakeModel


def run(*arguments: str) -> str:
    result = CliRunner().invoke(app, arguments)
    assert result.exit_code == 0, result.output
    return result.output


def test_ingest_and_search(fake: FakeModel) -> None:
    assert "36 added" in run("ingest")
    assert "36 unchanged" in run("ingest")
    assert "Supply Flights > Runway" in run("search", "ice runway thickness", "--limit", "1")
    assert "multi_hop" in run("evaluate-retrieval")
    assert "4417" not in run("search", "code of the steel cabinet")
    assert "4417" in run("search", "code of the steel cabinet", "--as", "medical")
    assert "every six hours" in run("search", "party calls the station", "--on", "2024-06-01")
    assert fake.prompts == []


def test_summaries_are_remembered_and_paid_for_once(fake: FakeModel) -> None:
    def describe(prompt: str) -> dict[str, object]:
        passages = re.findall(r"^\[\d+\] ", prompt, re.MULTILINE)
        return {"lines": ["A line with the word zanzibar."] * len(passages)}

    fake.on("lines", describe)
    assert "36 added" in run("ingest", "--summaries")
    assert len(fake.prompts_for("lines")) == 36
    assert "36 unchanged" in run("ingest")
    assert "zanzibar" not in run("search", "zanzibar")  # Found through it, but never shown.
    assert "36 updated" in run("ingest", "--no-summaries")
    assert len(fake.prompts_for("lines")) == 36


def test_an_index_from_another_embedder_is_refused(fake: FakeModel) -> None:
    run("ingest")
    other = Application(embedder=HashingEmbedder(dimensions=64))
    with pytest.raises(EmbedderChangedError, match="rag ingest"):
        _ = other.retriever
    other.ingestion().run()
    assert other.retriever
    result = CliRunner().invoke(app, ["search", "runway"])
    assert result.exit_code == 1 and "rag ingest" in result.output


def test_a_complaint_leads_to_the_steps_of_its_answer(fake: FakeModel) -> None:
    run("ingest")
    output = run("ask", "How thick must the ice runway be?", "-w", "standard")
    trace_id = output.split("rag traces ")[1].split()[0]
    assert "0 of 1 questions" in run("review")
    assert Application().traces.rate(trace_id, helpful=False, comment="Too short")
    review = run("review")
    assert trace_id in review and "Too short" in review and "1 of 1 questions" in review
    assert trace_id in run("traces")
    steps = run("traces", trace_id)
    for name in ("Conversational rewriting", "BM25 keyword search", "Rank fusion", "Model call"):
        assert name in steps
    assert CliRunner().invoke(app, ["traces", "nothing"]).exit_code == 1


def test_mass_deletion_ends_with_an_error(fake: FakeModel) -> None:
    run("ingest")
    shutil.rmtree("data/handbook")
    Path("data/handbook").mkdir()
    result = CliRunner().invoke(app, ["ingest"])
    assert result.exit_code == 1
    assert "36 of 36" in result.output
    assert "36 deleted" in run("ingest", "--allow-mass-deletion")


def test_ask_streams_an_answer_with_sources(fake: FakeModel) -> None:
    run("ingest")
    output = run("ask", "How thick must the ice runway be?", "-w", "standard")
    assert output.count("At least 1.2 metres [1].") == 1
    assert "[1] Supply Flights > Runway" in output


def test_ask_shows_the_corrected_answer_after_an_invalid_marker(fake: FakeModel) -> None:
    run("ingest")
    fake.on("answer", {"answer": "At least 1.2 metres [1][99].", "answered": True})
    output = run("ask", "How thick must the ice runway be?", "-w", "standard")
    assert "Removed invalid markers: [99]" in output
    assert "Corrected answer: At least 1.2 metres [1].\n" in output


def test_chat_remembers_earlier_turns(fake: FakeModel) -> None:
    run("ingest")
    typed = "How thick must the ice runway be?\nWho measures it?\n\n"
    result = CliRunner().invoke(app, ["chat", "-w", "standard"], input=typed)
    assert result.exit_code == 0, result.output
    first, second = fake.prompts_for("standalone_question")
    assert "(none)" in first
    assert "Assistant: At least 1.2 metres [1]." in second


def test_the_page_knows_what_each_workflow_costs(fake: FakeModel) -> None:
    run("ingest")
    overview = Application().evaluation().overview()
    assert {each["name"]: each["calls"] for each in overview["workflows"]} == {
        "standard": [2, 2],
        "two-pass": [3, 3],
        "multi-hop": [4, 7],
        "agent": [3, 14],
    }
    assert fake.prompts == []


def test_optimize_then_inspect_then_evaluate(fake: FakeModel) -> None:
    run("ingest")
    fake.on("diagnosis", {"diagnosis": "Vague.", "new_instruction": "Always cite [n]."})
    saved = "prompts/standard-gepa.json"
    output = run("optimize", "-w", "standard", "--step", "write_answer", "--budget", "20")
    assert f"Saved {saved}" in output
    assert fake.prompts_for("diagnosis")
    assert "write_answer.predict" in run("prompts", "-w", "standard", saved)
    output = run("evaluate", "-w", "standard", "-p", saved, "--kind", "single")
    assert "2.0 model calls per question" in output
    (report,) = Application().evaluations.recent()  # The web page lists it.
    assert (report["workflow"], report["questions"]) == ("standard", 3)
    assert report["prompts"] == "standard-gepa.json"
