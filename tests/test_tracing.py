import threading
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import dspy
import pytest

from agentic_rag.llm.ledger import CallLedger, CallRecord
from agentic_rag.tracing import (
    STOPPED,
    ModelCallTracer,
    Recorder,
    Technique,
    Trace,
    TraceStore,
    find_gaps,
    locate_loss,
    note,
    recording,
    stage,
)
from conftest import FakeModel


def test_stages_form_a_tree_and_are_announced_twice() -> None:
    heard: list[tuple[int, str]] = []
    recorder = Recorder(lambda stage: heard.append((stage["id"], stage["state"])))
    with recording(recorder), stage(Technique.SEARCH, "bridge") as search:
        with stage(Technique.KEYWORDS):
            note("3 matches", words=["bridge"])
        search.note("1 passage")
    first, second = recorder.stages()
    assert (first["technique"], first["title"], first["summary"]) == (
        "search",
        "bridge",
        "1 passage",
    )
    assert (second["parent"], second["details"]) == (first["id"], {"words": ["bridge"]})
    assert heard == [(1, "running"), (2, "running"), (2, "done"), (1, "done")]


def test_nothing_is_kept_without_a_recorder() -> None:
    with stage(Technique.SEARCH) as this:
        this.note("fine")
    note("also fine")


def test_a_failure_is_recorded_and_passed_on() -> None:
    recorder = Recorder()
    with recording(recorder), pytest.raises(ValueError), stage(Technique.GRAPH):
        raise ValueError("No luck")
    (failed,) = recorder.stages()
    assert (failed["state"], failed["summary"]) == ("failed", "ValueError: No luck")


def test_a_saved_reply_is_told_apart_from_a_real_request() -> None:
    """DSPy's cache returns the same object as the engine, so only the engine knows."""
    ledger = CallLedger()

    class PaidModel(FakeModel):
        def complete(self, request: Any) -> Any:
            ledger.add(CallRecord("fake", 0.1, 1, 1, 0.25))
            return super().complete(request)

    engine = PaidModel().on("answer", {"answer": "x"})
    lm = dspy.LM("fake/low/tracing-test", engine=engine, cache=True, num_retries=0)
    recorder = Recorder()
    question = f"q {datetime.now().timestamp()}"
    with recording(recorder), dspy.context(lm=lm, callbacks=[ModelCallTracer()]):
        for _ in range(2):
            dspy.Predict("question -> answer")(question=question)
    first, second = (s["details"] for s in recorder.stages())
    assert (first["saved_reply"], first["cost_usd"]) == (False, 0.25)
    assert second["saved_reply"] is True and "cost_usd" not in second
    assert question in first["prompt"] and first["effort"] == "low"
    assert first["reply"]


def trace(name: str, **changes: Any) -> Trace:
    values: dict[str, Any] = {
        "id": name,
        "asked_at": datetime.now(),
        "workflow": "standard",
        "question": f"Question {name}?",
        "answer": "Yes [1].",
        "answered": True,
        "stages": [],
    }
    return Trace(**(values | changes))


def test_traces_and_opinions_are_kept(tmp_path: Path) -> None:
    store = TraceStore(tmp_path / "new" / "traces")
    old = trace("old", asked_at=datetime.now() - timedelta(days=30))
    full = trace("full", stages=[{"id": 1, "summary": "é"}], reader="medical on 2026-01-15")
    for each in (old, full):
        store.save(each)
    assert [t.id for t in store.recent()] == ["full", "old"]
    assert [t.id for t in store.since(7)] == ["full"]
    loaded = store.get("full")
    assert loaded is not None
    assert (loaded.stages, loaded.reader, loaded.helpful) == (full.stages, full.reader, None)

    assert store.rate("full", helpful=False, comment="Wrong")
    assert store.rate("full", helpful=True)
    changed = store.get("full")
    assert changed is not None and (changed.helpful, changed.comment) == (True, "")
    assert not store.rate("nothing", helpful=True)
    assert store.get("nothing") is None


def test_a_trace_is_a_file_that_a_person_can_read(tmp_path: Path) -> None:
    store = TraceStore(tmp_path)
    store.save(trace("abc", asked_at=datetime(2026, 1, 15, 14, 3, 59), question="Où est Mara?"))
    path = store.path("abc")
    assert path is not None and path.name == "2026-01-15_14-03-59_abc.json"
    assert "Où est Mara?" in path.read_text()
    store.rate("abc", helpful=False, comment="Wrong pier")
    assert len(list(tmp_path.iterdir())) == 1  # The opinion goes into the same file.
    assert "Wrong pier" in path.read_text()


def test_a_damaged_file_does_not_hide_the_others(tmp_path: Path) -> None:
    store = TraceStore(tmp_path)
    store.save(trace("fine"))
    (tmp_path / "2026-01-01_00-00-00_half.json").write_text('{"id": "half"')
    (tmp_path / "2026-01-01_00-00-00_other.json").write_text('{"id": "other"}')
    assert [each.id for each in store.recent()] == ["fine"]
    assert store.get("half") is None and store.get("other") is None


@pytest.mark.parametrize("name", ["*", "../secret", "", "a/b", "[a-z]"])
def test_an_id_cannot_reach_other_files(tmp_path: Path, name: str) -> None:
    (tmp_path / "2026-01-01_00-00-00_secret.json").write_text("{}")
    store = TraceStore(tmp_path / "traces")
    store.save(trace("fine"))
    assert store.path(name) is None


def test_answers_can_be_saved_from_many_threads(tmp_path: Path) -> None:
    store = TraceStore(tmp_path / "traces")
    threads = [threading.Thread(target=store.save, args=(trace(str(n)),)) for n in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(store.recent()) == 8


def _stages(candidates: list[str], results: list[str], sent: list[str]) -> list[dict[str, Any]]:
    rows = [{"id": key} for key in results]
    return [
        {"technique": "search", "details": {"candidates": candidates, "results": rows}},
        {"technique": "context", "details": {"sent": [{"id": key} for key in sent]}},
    ]


@pytest.mark.parametrize(
    ("stages", "place"),
    [
        (_stages(["b"], ["b"], ["b"]), "retrieval"),
        (_stages(["a", "b"], ["b"], ["b"]), "ranking"),
        (_stages(["a", "b"], ["a", "b"], ["b"]), "context"),
        (_stages(["a"], ["a"], ["a"]), "generation"),
        ([], "retrieval"),
    ],
)
def test_the_first_place_that_lost_the_fact_is_named(
    stages: list[dict[str, Any]], place: str
) -> None:
    texts = {"a": "Mara Lind", "b": "Something else"}
    assert locate_loss(stages, lambda text: "Mara" in text, texts.__getitem__).startswith(place)


def test_complaints_come_first_and_praise_is_left_out() -> None:
    traces = [
        trace("fine"),
        trace("liked", answered=False, helpful=True),
        trace("open", answered=False, stages=_stages(["a"], ["a"], ["a"])),
        trace("broken", error="No luck"),
        trace("left", answered=False, error=STOPPED),
        trace("disliked", helpful=False),
    ]
    gaps = find_gaps(traces)
    assert [gap.trace.id for gap in gaps] == ["disliked", "open", "broken"]
    assert "No passage" in gaps[0].reason
    assert "none has the answer" in gaps[1].reason
    assert "No luck" in gaps[2].reason
