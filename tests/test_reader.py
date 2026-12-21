"""Nobody gets to see a passage that they may not read, or that does not count on their day."""

import re
from dataclasses import replace
from datetime import date

import dspy
import pytest

from agentic_rag.application import Application, WorkflowName
from agentic_rag.domain import Chunk, Reader
from agentic_rag.reading import current_reader, reading_as
from agentic_rag.retrieval import Corpus, KeywordRetriever, SearchQuery
from agentic_rag.steps import Search
from agentic_rag.workflows import Workflow
from conftest import FakeModel, make_chunk

HARBOUR = Reader(frozenset({"harbour"}))
PUBLIC = make_chunk("ferries", "The gate code is on the wall.")
SECRET = replace(make_chunk("codes", "The gate code is 7788."), access=("harbour", "police"))
OLD = replace(
    make_chunk("codes-old", "The gate code was 1122."),
    valid_from=date(2023, 1, 1),
    valid_until=date(2024, 1, 1),
)
LATER = replace(make_chunk("codes-new", "The gate code will be 9900."), valid_from=date(2090, 1, 1))
ALL = [PUBLIC, SECRET, OLD, LATER]


def find(reader: Reader | None) -> set[str]:
    search = Search(KeywordRetriever(ALL), corpus=Corpus(ALL))
    query = SearchQuery("gate code", reader=HARBOUR)  # The query cannot smuggle in another reader.
    if reader is None:
        return {hit.chunk.document_id for hit in search(query=query)}
    with reading_as(reader):
        return {hit.chunk.document_id for hit in search(query=query)}


def test_without_a_reader_only_public_and_current_passages_are_found() -> None:
    assert find(None) == {"ferries"}


def test_roles_and_days_open_other_passages() -> None:
    assert find(HARBOUR) == {"ferries", "codes"}
    assert find(Reader(frozenset({"cook"}))) == {"ferries"}
    assert find(Reader(on=date(2023, 6, 1))) == {"ferries", "codes-old"}
    assert find(Reader(on=date(2024, 1, 1))) == {"ferries"}  # The last day is not included.
    assert find(Reader(on=date(2090, 1, 1))) == {"ferries", "codes-new"}


def test_the_reader_ends_with_its_block() -> None:
    with pytest.raises(RuntimeError), reading_as(HARBOUR):
        raise RuntimeError
    assert current_reader() == Reader()


def test_titles_are_filtered_too() -> None:
    corpus = Corpus(ALL)
    assert corpus.titles() == ["Ferries"]
    with reading_as(HARBOUR):
        assert corpus.titles() == ["Codes", "Ferries"]
    assert corpus.roles() == ["harbour", "police"]
    assert corpus.hidden_from(Reader()) == (1, 2)


@pytest.mark.parametrize("name", list(WorkflowName))
def test_no_prompt_of_any_workflow_holds_a_secret(fake: FakeModel, name: WorkflowName) -> None:
    """Checks every prompt, because the answer alone does not show what the model was told."""
    from agentic_rag import application as module

    application = Application(models=module.LanguageModels("fake"))
    application.ingestion().run()
    question = "What is the code of the steel cabinet in the clinic?"
    fake.on("searches", {"searches": [{"query": question, "required_words": []}]})
    fake.on("plan", {"plan": "...", "enough": True, "missing": ""})
    fake.on("document_ids", {"document_ids": ["medical-care", "medicine-cabinet"]})
    workflow = application.workflow(name)

    def prompts(reader: Reader) -> str:
        fake.prompts.clear()
        fake.on(
            "next_thought",
            _call("look_up", question=question),
            _call("submit", answer="Done [1].", answered=True),
        )
        _run(application, workflow, question, reader)
        return "\n".join(prompt for _, prompt in fake.prompts)

    public = prompts(Reader())
    assert "steel cabinet" in public
    for secret in ("4417", "Medicine Cabinet", "Health Notes", "Season Budget"):
        assert secret not in public
    assert "4417" in prompts(Reader(frozenset({"medical"})))


def _call(name: str, **args: object) -> dict[str, object]:
    return {"next_thought": "...", "tool_calls": {"tool_calls": [{"name": name, "args": args}]}}


def _run(app: Application, workflow: Workflow, question: str, reader: Reader) -> dspy.Prediction:
    app.connect()
    return workflow(question=question, reader=reader)


def test_a_section_is_put_together_from_its_pieces() -> None:
    pieces = [
        make_chunk("heater", "It burns diesel.", 0, "Heater"),
        make_chunk("heater", "If it goes out, wait.", 1, "Heater"),
        make_chunk("heater", "Tie the doors.", 2, "Leaving"),
    ]
    corpus = Corpus(pieces)
    whole = corpus.whole_section(pieces[1])
    assert whole.id == "heater#0-1"
    assert re.sub(r"\s+", " ", whole.text) == "It burns diesel. If it goes out, wait."
    assert corpus.whole_section(pieces[2]) is pieces[2]
    assert corpus.text_of("heater#0-1") == corpus.text_of("heater#0") == whole.text

    search = Search(KeywordRetriever(pieces), corpus=corpus, limit=2)
    hits: list[Chunk] = [hit.chunk for hit in search(query=SearchQuery("diesel wait", limit=2))]
    assert hits == [whole]  # Both pieces matched, and the section is sent once.
