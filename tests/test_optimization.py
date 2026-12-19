import json

import dspy
import pytest

from agentic_rag.evaluation import Case, default_metric
from agentic_rag.optimization import (
    BootstrapOptimizer,
    GeneralRuleProposer,
    GepaOptimizer,
    MiproOptimizer,
    PromptOptimizer,
    StepRotation,
)
from agentic_rag.retrieval import KeywordRetriever
from agentic_rag.steps import ParseQuestion, Search, WriteAnswer
from agentic_rag.workflows import StandardWorkflow, Workflow
from conftest import FakeModel

GOOD_RULE = "Always name the source."
NAMES = ["parse_question.predict", "write_answer.predict"]


@pytest.fixture
def workflow(retriever: KeywordRetriever) -> Workflow:
    return StandardWorkflow(ParseQuestion(), Search(retriever, limit=2), WriteAnswer())


@pytest.fixture
def cases() -> list[Case]:
    return [
        Case(
            id=f"q{number}",
            kind="single",
            question=f"What does the ferry cost on day {number}?",
            answer="4 coins",
            facts=("4 coins",),
            sources=("ferries",),
        )
        for number in range(4)
    ]


class InstructedModel(FakeModel):
    """Only answers well when its instructions contain the good rule."""

    def complete(self, request):  # type: ignore[no-untyped-def]
        good = GOOD_RULE in str(request.system) + str(request.messages)
        text = "It costs 4 coins [1]." if good else "It costs money."
        self.on("answer", {"answer": text, "answered": True})
        return super().complete(request)


@pytest.fixture
def instructed() -> InstructedModel:
    fake = InstructedModel()
    question = {"standalone_question": "ferry cost", "separate_questions": ["ferry cost"]}
    fake.on("standalone_question", question)
    fake.on("diagnosis", {"diagnosis": "No source.", "new_instruction": GOOD_RULE})
    return fake


def instructions(workflow: Workflow) -> dict[str, str]:
    return {name: p.signature.instructions for name, p in workflow.named_predictors()}


def test_gepa_rewrites_only_the_chosen_step(
    instructed: InstructedModel, workflow: Workflow, cases: list[Case]
) -> None:
    before = instructions(workflow)
    lm = dspy.LM("fake/model", engine=instructed, cache=False)
    with dspy.context(lm=lm, adapter=dspy.XMLAdapter()):
        optimizer = GepaOptimizer(
            default_metric(), reflection_model=lm, steps=["write_answer"], max_runs=24, threads=1
        )
        improved = optimizer.optimize(workflow, cases[:2], cases[2:])
    after = instructions(improved)
    assert after["write_answer.predict"] == GOOD_RULE
    assert after["parse_question.predict"] == before["parse_question.predict"]
    assert instructions(workflow) == before
    reflection = instructed.prompts_for("diagnosis")[0]
    assert "Missing from the answer" in reflection


def test_bootstrap_collects_examples_from_good_runs(
    model: FakeModel, workflow: Workflow, cases: list[Case]
) -> None:
    model.on("answer", {"answer": "It costs 4 coins [1].", "answered": True})
    improved = BootstrapOptimizer(default_metric(), max_examples=2).optimize(workflow, cases, [])
    demos = {name: len(p.demos) for name, p in improved.named_predictors()}
    assert demos == {"parse_question.predict": 2, "write_answer.predict": 2}
    assert all(not p.demos for _, p in workflow.named_predictors())


def test_bootstrap_ignores_bad_runs(
    model: FakeModel, workflow: Workflow, cases: list[Case]
) -> None:
    model.on("answer", {"answer": "No idea.", "answered": True})
    improved = BootstrapOptimizer(default_metric()).optimize(workflow, cases, [])
    assert all(not p.demos for _, p in improved.named_predictors())


def test_mipro_runs_behind_the_same_interface(
    instructed: InstructedModel, workflow: Workflow, cases: list[Case]
) -> None:
    # MIPROv2 asks for dataset and program descriptions before it writes instructions.
    for field in ("observations", "summary", "program_description", "module_description"):
        instructed.on(field, {})
    instructed.on("proposed_instruction", {"proposed_instruction": GOOD_RULE})
    lm = dspy.LM("fake/model", engine=instructed, cache=False)
    with dspy.context(lm=lm, adapter=dspy.XMLAdapter()):
        optimizer: PromptOptimizer = MiproOptimizer(
            default_metric(), task_model=lm, prompt_model=lm, candidates=2, trials=4, threads=1
        )
        improved = optimizer.optimize(workflow, cases[:2], cases[2:])
    assert instructions(improved)["write_answer.predict"] == GOOD_RULE


def test_rotation_takes_turns_and_rejects_unknown_steps() -> None:
    rotation = StepRotation.for_steps(NAMES, [])
    picks = [rotation(None, [], [], 0, {})[0] for _ in range(3)]
    assert picks == [NAMES[0], NAMES[1], NAMES[0]]
    assert StepRotation.for_steps(NAMES, ["write_answer"])(None, [], [], 0, {}) == [NAMES[1]]
    with pytest.raises(ValueError, match="Unknown steps"):
        StepRotation.for_steps(NAMES, ["write_poem"])


def test_proposer_keeps_the_old_text_when_the_new_one_is_unusable(model: FakeModel) -> None:
    runs = {"a": [{"Inputs": {"question": "x" * 9000}, "Feedback": "Too vague."}]}
    proposer = GeneralRuleProposer(max_words=10)
    for bad in ("", "word " * 50):
        model.on("diagnosis", {"diagnosis": "d", "new_instruction": bad})
        assert proposer({"a": "old"}, runs, ["a"]) == {"a": "old"}
    model.on("diagnosis", {"diagnosis": "d", "new_instruction": "Be exact."})
    assert proposer({"a": "old"}, runs, ["a", "never_ran"]) == {"a": "Be exact."}
    assert all("Too vague." in prompt for prompt in model.prompts_for("diagnosis"))


def test_saved_prompts_hold_no_model_settings(workflow: Workflow, tmp_path: object) -> None:
    path = f"{tmp_path}/prompts.json"
    workflow.save(path)
    with open(path) as file:
        saved = json.load(file)
    assert set(saved) == {*NAMES, "metadata"}
    assert all(saved[name]["lm"] is None for name in NAMES)
