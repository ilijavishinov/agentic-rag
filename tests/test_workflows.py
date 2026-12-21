import dspy
import pytest

from agentic_rag.retrieval import KeywordRetriever, RelaxingRetriever
from agentic_rag.steps import (
    CheckEvidence,
    ParseQuestion,
    PickDocuments,
    PlanSearches,
    Search,
    StepSettings,
    WriteAnswer,
)
from agentic_rag.workflows import (
    AgentWorkflow,
    MultiHopWorkflow,
    StandardWorkflow,
    TwoPassWorkflow,
)
from conftest import FakeModel

QUESTION = "What is the name of the person who may close the north bridge?"
TITLES = ["Bridges", "Ferries", "People"]


def answer(text: str, answered: bool = True) -> dict[str, object]:
    return {"answer": text, "answered": answered}


def plan(*queries: str, required: tuple[str, ...] = ()) -> dict[str, object]:
    return {"searches": [{"query": q, "required_words": list(required)} for q in queries]}


def call(name: str, **args: object) -> dict[str, object]:
    return {"next_thought": "...", "tool_calls": {"tool_calls": [{"name": name, "args": args}]}}


@pytest.fixture
def search(retriever: KeywordRetriever) -> Search:
    return Search(RelaxingRetriever(retriever), limit=1)


@pytest.fixture
def multi_hop(search: Search) -> MultiHopWorkflow:
    return MultiHopWorkflow(
        ParseQuestion(),
        PlanSearches(StepSettings(adapter=dspy.JSONAdapter())),
        search,
        CheckEvidence(),
        WriteAnswer(),
        lambda: TITLES,
        max_hops=3,
    )


@pytest.fixture
def agent(search: Search) -> AgentWorkflow:
    return AgentWorkflow(ParseQuestion(), search, WriteAnswer(), lambda: TITLES, max_turns=4)


def test_standard_searches_once_per_part(model: FakeModel, search: Search) -> None:
    model.on(
        "standalone_question",
        {"standalone_question": "both", "separate_questions": ["blue bridge", "ferry costs"]},
    )
    model.on("answer", answer("The south one [1], 4 coins [2], maybe [7]."))
    result = StandardWorkflow(ParseQuestion(), search, WriteAnswer())(question="both")
    assert result.searches == ("blue bridge", "ferry costs")
    assert [chunk.id for chunk in result.passages] == ["bridges#1", "ferries#0"]
    assert result.answer == "The south one [1], 4 coins [2], maybe."
    assert result.rejected_markers == (7,)


def test_two_pass_searches_again_inside_the_chosen_documents(
    model: FakeModel, search: Search
) -> None:
    model.on("document_ids", {"document_ids": ["bridges"]})
    model.on("answer", answer("The harbour master [1]."))
    workflow = TwoPassWorkflow(ParseQuestion(), search, PickDocuments(), WriteAnswer())
    result = workflow(question="harbour master north")
    # The limit is 1, plus one extra place for the chosen document.
    assert [chunk.id for chunk in result.passages] == ["bridges#0", "people#0"]


def test_multi_hop_uses_what_it_found_to_search_again(
    model: FakeModel, multi_hop: MultiHopWorkflow
) -> None:
    model.on("searches", plan("close north bridge"), plan("harbour master name"))
    model.on(
        "enough",
        {"enough": False, "missing": "the name of the harbour master"},
        {"enough": True, "missing": ""},
    )
    model.on("answer", answer("Mara Lind [2], the harbour master [1]."))
    result = multi_hop(question=QUESTION)

    assert result.searches == ("close north bridge", "harbour master name")
    assert [citation.document_id for citation in result.citations] == ["bridges", "people"]
    # An empty `missing` is a normal reply and must not cause a second, paid attempt.
    assert len(model.prompts_for("enough")) == 2
    second_plan = model.prompts_for("searches")[1]
    assert "only be closed by the harbour master" in second_plan
    assert "the name of the harbour master" in second_plan
    assert "Ferries" in second_plan


def test_multi_hop_stops_at_the_limit_without_a_useless_check(
    model: FakeModel, multi_hop: MultiHopWorkflow
) -> None:
    model.on("searches", *(plan(f"bridge {n}") for n in range(5)))
    model.on("enough", {"enough": False, "missing": "more"})
    model.on("answer", answer("Not found.", answered=False))
    result = multi_hop(question=QUESTION)
    assert len(result.searches) == 3
    assert len(model.prompts_for("enough")) == 2
    assert result.answered is False


def test_multi_hop_stops_when_the_plan_has_nothing_new(
    model: FakeModel, multi_hop: MultiHopWorkflow
) -> None:
    model.on("searches", plan("north bridge"))
    model.on("enough", {"enough": False, "missing": "more"})
    model.on("answer", answer("Not found."))
    assert multi_hop(question=QUESTION).searches == ("north bridge",)


def test_multi_hop_relaxes_a_search_that_is_too_strict(
    model: FakeModel, multi_hop: MultiHopWorkflow
) -> None:
    model.on("searches", plan("north bridge", required=("drawbridge",)))
    model.on("enough", {"enough": True, "missing": ""})
    model.on("answer", answer("ok"))
    assert [chunk.id for chunk in multi_hop(question=QUESTION).passages] == ["bridges#0"]


def test_agent_looks_up_facts_and_keeps_their_numbers(
    model: FakeModel, agent: AgentWorkflow
) -> None:
    model.on(
        "next_thought",
        call("look_up", question="Who may close the north bridge?"),
        call("look_up", question="Who is the harbour master?"),
        call("submit", answer="Mara Lind [2], the harbour master [1].", answered=True),
    )
    model.on("answer", answer("The harbour master [1]."), answer("Mara Lind [2]."))
    result = agent(question=QUESTION)
    assert result.answer == "Mara Lind [2], the harbour master [1]."
    assert [citation.document_id for citation in result.citations] == ["bridges", "people"]
    assert "[2] People" in model.prompts_for("answer")[1]
    assert "The harbour master [1]." in model.prompts_for("next_thought")[1]


def test_a_copied_agent_uses_its_own_prompts(model: FakeModel, agent: AgentWorkflow) -> None:
    """Optimizers change copies. The tool of a copy must not call the original's steps."""
    copy = agent.deepcopy()
    predictor = copy.look_up.write_answer.predict
    predictor.signature = predictor.signature.with_instructions("ANSWER LIKE A PIRATE")
    seen: list[str] = []

    class Recorder(dspy.utils.callback.BaseCallback):  # type: ignore[misc]
        def on_module_start(self, call_id: str, instance: object, inputs: object) -> None:
            if isinstance(instance, dspy.Predict):
                seen.append(instance.signature.instructions)

    model.on(
        "next_thought",
        call("look_up", question="north bridge"),
        call("submit", answer="Done [1].", answered=True),
    )
    model.on("answer", answer("The harbour master [1]."))
    with dspy.context(callbacks=[Recorder()]):
        copy(question=QUESTION)
    assert "ANSWER LIKE A PIRATE" in seen


def test_saved_prompts_can_be_loaded_again(
    model: FakeModel, search: Search, tmp_path: object
) -> None:
    workflow = StandardWorkflow(ParseQuestion(), search, WriteAnswer())
    predictor = workflow.write_answer.predict
    predictor.signature = predictor.signature.with_instructions("New instruction")
    path = f"{tmp_path}/prompts.json"
    workflow.save(path)
    fresh = StandardWorkflow(ParseQuestion(), search, WriteAnswer())
    fresh.load(path)
    assert fresh.write_answer.predict.signature.instructions == "New instruction"
