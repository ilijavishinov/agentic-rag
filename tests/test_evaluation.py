from pathlib import Path

import dspy
import pytest

from agentic_rag.domain import Citation
from agentic_rag.evaluation import (
    Assessment,
    Case,
    CitationMetric,
    CombinedMetric,
    Evaluator,
    FactMetric,
    JudgeMetric,
    Kind,
    Metric,
    SourceRecallMetric,
    default_metric,
    evaluate_search,
    load_cases,
    split_cases,
)
from agentic_rag.evaluation.metrics import states
from agentic_rag.ingestion import HeadingChunker, MarkdownFolder
from agentic_rag.ingestion.versions import with_validity
from agentic_rag.retrieval import KeywordRetriever
from agentic_rag.steps import ParseQuestion, Search, WriteAnswer
from agentic_rag.text import normalize
from agentic_rag.workflows import StandardWorkflow
from conftest import FakeModel, make_chunk

DATA = Path(__file__).parents[1] / "data"


def case(**changes: object) -> Case:
    values = {
        "id": "x",
        "kind": "multi_hop",
        "question": "Who may close the north bridge?",
        "answer": "Mara Lind, at 8.",
        "facts": ["Mara Lind|Lind", "8"],
        "sources": ["bridges", "people"],
    }
    return Case.model_validate(values | changes)


def predict(answer: str, cited: tuple[str, ...] = (), **changes: object) -> dspy.Prediction:
    citations = tuple(Citation(n, f"{key}#0", key, key) for n, key in enumerate(cited, 1))
    values = {
        "answer": answer,
        "answered": True,
        "citations": citations,
        "rejected_markers": (),
        "passages": (make_chunk("bridges", "text"),),
        "searches": ("north bridge",),
    }
    return dspy.Prediction(**(values | changes))


@pytest.mark.parametrize(
    ("answer", "score"),
    [
        ("It is Mara Lind, at 8.", 1.0),
        ("LIND does it at 8 o'clock", 1.0),
        ("Mara Lind [8]", 0.5),  # A citation marker is not a fact.
        ("Lind, at 18 or 80 or 1.8", 0.5),
        ("Nobody", 0.0),
    ],
)
def test_facts_are_matched_as_whole_words(answer: str, score: float) -> None:
    assert FactMetric().assess(case(), predict(answer)).score == score


@pytest.mark.parametrize(
    ("fact", "right", "wrong"),
    [
        ("six|6", ["Six people", "6 seats", "**6**"], ["sixteen", "twenty-six", "6.5", "6:30"]),
        ("4 °C", ["+4 °C", "2-4 °C", "**4** °C"], ["-4 °C", "\u22124 °C", "14 °C"]),
        ("1 m", ["1 m long"], ["1 minute", "1 mm"]),
        ("22 l*", ["**22** litres", "22 l/h"], ["122 litres", "22 kilos"]),
        ("240*", ["240 km", "240km"], ["2400 km", "1,240 km", "240.5 km"]),
        ("11:00*", ["9:00-11:00", "9:00\u201311:00", "11:00am"], ["11:001"]),
    ],
)
def test_parts_of_words_and_numbers_do_not_count(
    fact: str, right: list[str], wrong: list[str]
) -> None:
    def score(answer: str) -> float:
        return FactMetric().assess(case(facts=[fact]), predict(answer)).score

    assert {answer: score(answer) for answer in right} == dict.fromkeys(right, 1.0)
    assert {answer: score(answer) for answer in wrong} == dict.fromkeys(wrong, 0.0)


def test_every_reference_answer_states_its_own_facts() -> None:
    for item in load_cases(DATA / "questions.json"):
        assessment = FactMetric().assess(item, predict(item.answer, answered=item.answerable))
        assert assessment.score == 1, f"{item.id}: {assessment.feedback}"


def test_giving_up_is_only_right_when_there_is_no_answer() -> None:
    unanswerable = case(kind="unanswerable", facts=[], sources=[])
    refusal = predict("It does not say.", answered=False)
    assert FactMetric().assess(unanswerable, refusal).score == 1
    assert FactMetric().assess(unanswerable, predict("Yes.")).score == 0
    assert FactMetric().assess(case(), refusal).score == 0


def test_citations_must_cover_the_sources_and_be_real() -> None:
    metric = CitationMetric()
    assert metric.assess(case(), predict("", cited=("bridges", "people"))).score == 1
    assert metric.assess(case(), predict("", cited=("bridges",))).score == 0.5
    invented = predict("", cited=("bridges", "people"), rejected_markers=(9,))
    assert metric.assess(case(), invented).score == 0.5


def test_source_recall_names_the_failed_searches() -> None:
    assessment = SourceRecallMetric().assess(case(), predict(""))
    assert assessment is not None
    assert assessment.score == 0.5
    assert "north bridge" in assessment.feedback and "people" in assessment.feedback


def test_combining_skips_metrics_that_do_not_apply() -> None:
    class Fixed(Metric):
        def __init__(self, result: Assessment | None) -> None:
            self._result = result

        def assess(self, case: Case, prediction: dspy.Prediction) -> Assessment | None:
            return self._result

    good, bad = Fixed(Assessment(1.0, "good")), Fixed(Assessment(0.0, "bad"))
    combined = CombinedMetric(
        [(3, good), (1, bad), (5, Fixed(None)), (0, Fixed(Assessment(0, "x")))]
    )
    assert combined.assess(case(), predict("")) == Assessment(0.75, "good bad x")


def test_judge_turns_a_grade_into_a_score(model: FakeModel) -> None:
    model.on("explanation", {"explanation": "Half of it.", "grade": 2})
    assert JudgeMetric().assess(case(), predict("Lind")) == Assessment(0.5, "Half of it.")


def test_adding_questions_never_moves_old_ones() -> None:
    old = [case(id=f"q{n}") for n in range(50)]
    before = split_cases(old)
    after = split_cases([case(id=f"new{n}") for n in range(50)] + old[::-1])
    assert min(len(before.train), len(before.validation), len(before.holdout)) > 0
    assert set(before.train) <= set(after.train)
    assert set(before.holdout) <= set(after.holdout)


def test_any_of_several_equal_sources_is_enough() -> None:
    item = case(sources=["bridges|board", "people"])
    assert item.missing_sources({"board"}) == ["people"]
    assert item.missing_sources({"bridges", "people"}) == []


def test_the_answer_key_fits_the_handbook() -> None:
    """A mistake in the key looks like a mistake of the model, so the key is checked first."""
    documents = {d.id: d for d in with_validity(MarkdownFolder(DATA / "handbook").load())}
    cases = load_cases(DATA / "questions.json")
    for item in cases:
        assert bool(item.facts) == item.answerable, item.id
        visible = {
            key: normalize(document.text)
            for key, document in documents.items()
            for chunk in HeadingChunker().split(document)[:1]
            if chunk.may_be_read_by(item.reader) and chunk.is_valid_on(item.reader.day)
        }
        needed = [source.split("|") for source in item.sources]
        assert all(option in visible for options in needed for option in options), item.id
        for fact in item.facts:
            # Several files say "+4 °C" or "2nd month" in one way, and answers in many.
            assert any(states(visible[option], fact) for options in needed for option in options), (
                item.id,
                fact,
            )
        assert not any(states(normalize(item.answer), words) for words in item.forbidden), item.id
        if not item.answerable and item.forbidden:
            # Public pages may name the same person, but never the whole secret.
            assert not all(
                any(states(text, words) for text in visible.values()) for words in item.forbidden
            ), item.id
    split = split_cases(cases)
    for group in (split.train, split.holdout):
        assert {Kind.SINGLE, Kind.COMPOUND, Kind.MULTI_HOP, Kind.FRESHNESS, Kind.ACCESS} <= {
            item.kind for item in group
        }


def test_saying_something_forbidden_scores_nothing() -> None:
    item = case(forbidden=["Bo Berg"])
    assert FactMetric().assess(item, predict("Mara Lind at 8, not Bo Berg")).score == 0
    unanswerable = case(facts=[], sources=[], forbidden=["7788"])
    leak = predict("I must not say that it is 7788.", answered=False)
    assert FactMetric().assess(unanswerable, leak).score == 0


def test_evaluator_separates_answer_and_search_quality(
    model: FakeModel, retriever: KeywordRetriever
) -> None:
    model.on("answer", {"answer": "The harbour master [1].", "answered": True})
    workflow = StandardWorkflow(ParseQuestion(), Search(retriever, limit=1), WriteAnswer())
    cases = [case(), case(id="y", kind="single", facts=["harbour master"], sources=["bridges"])]
    report = Evaluator(cases, default_metric(), threads=2).run(workflow)

    table = report.by_kind()
    assert table[Kind.SINGLE] == (1, 1.0, 1.0)
    count, score, recall = table[Kind.MULTI_HOP]
    assert (count, recall) == (1, 0.5)
    assert score == pytest.approx(0.15)
    assert report.calls_per_question == 2


def test_calls_of_the_judge_are_not_counted(model: FakeModel, retriever: KeywordRetriever) -> None:
    model.on("answer", {"answer": "Mara Lind, at 8 [1].", "answered": True})
    model.on("explanation", {"explanation": "Right.", "grade": 4})
    workflow = StandardWorkflow(ParseQuestion(), Search(retriever), WriteAnswer())
    report = Evaluator([case()], default_metric(JudgeMetric())).run(workflow)
    assert len(model.prompts_for("explanation")) == 1
    assert report.calls_per_question == 2


def test_evaluator_counts_a_crash_as_zero(model: FakeModel, retriever: KeywordRetriever) -> None:
    model.on("answer", {"answer": "x", "answered": "not a boolean"})
    workflow = StandardWorkflow(ParseQuestion(), Search(retriever), WriteAnswer())
    report = Evaluator([case()], default_metric()).run(workflow)
    assert report.score == 0
    assert "failed" in report.rows[0].feedback


def test_search_evaluation_needs_no_model(retriever: KeywordRetriever) -> None:
    question = case(question="close the north bridge", kind="single", sources=["bridges"])
    report = evaluate_search(retriever.search, [question])[Kind.SINGLE]
    assert (report.recall, report.reciprocal_rank) == (1.0, 1.0)
