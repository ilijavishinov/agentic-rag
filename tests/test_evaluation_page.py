"""Evaluations as the page runs them: live, one at a time, stoppable and kept as files."""

import asyncio
import json
import threading
from pathlib import Path
from typing import Any

import pytest
from starlette.testclient import TestClient

from agentic_rag.evaluation import (
    Case,
    EvaluationBusyError,
    EvaluationPlan,
    EvaluationService,
    EvaluationStore,
    Part,
    default_metric,
)
from agentic_rag.retrieval import Corpus, KeywordRetriever
from agentic_rag.steps import ParseQuestion, Search, WriteAnswer
from agentic_rag.web import create_web_app
from agentic_rag.workflows import StandardWorkflow
from conftest import FakeModel, echo_question

PLAN = EvaluationPlan(workflow="standard", part=Part.ALL)


def case(name: str, question: str, facts: tuple[str, ...], source: str) -> Case:
    return Case(
        id=name, kind="single", question=question, answer="x", facts=facts, sources=(source,)
    )


CASES = [
    case("ferry", "What does the ferry cost?", ("4 coins",), "ferries"),
    case("paint", "Which bridge is painted blue?", ("south",), "bridges"),
    case("master", "Who is the harbour master?", ("Mara Lind",), "people"),
]


@pytest.fixture
def service(model: FakeModel, retriever: KeywordRetriever, tmp_path: Path) -> EvaluationService:
    model.on("answer", {"answer": "It costs 4 coins [1].", "answered": True})
    workflow = StandardWorkflow(ParseQuestion(), Search(retriever), WriteAnswer())
    return EvaluationService(
        CASES,
        {"standard": workflow},
        lambda judge: default_metric(),
        EvaluationStore(tmp_path / "evaluations"),
        search=retriever.search,
        text_of=Corpus(retriever._chunks).text_of,
        setup="4 results",
    )


async def collect(service: EvaluationService, plan: EvaluationPlan = PLAN) -> list[dict[str, Any]]:
    return [event async for event in service.run(plan)]


def test_every_question_arrives_once_and_the_report_is_kept(
    service: EvaluationService, tmp_path: Path
) -> None:
    events = asyncio.run(collect(service))
    assert events[0] == {"type": "started", "questions": 3}
    rows = {event["row"]["id"]: event["row"] for event in events[1:-1]}
    assert set(rows) == {"ferry", "paint", "master"} and len(events) == 5
    assert rows["ferry"]["score"] == 1.0
    assert rows["ferry"]["calls"] == 2
    assert rows["paint"]["lost_in"].startswith("generation")  # It was found but not used.
    assert {stage["technique"] for stage in rows["ferry"]["stages"]} >= {"search", "model_call"}

    report = service.report(events[-1]["id"])
    assert report is not None
    assert [row["id"] for row in report["rows"]] == ["ferry", "paint", "master"]
    assert (report["questions"], report["calls"], report["setup"]) == (3, 6, "4 results")
    (listed,) = service.overview()["reports"]
    assert listed["id"] == report["id"] and "rows" not in listed
    (file,) = (tmp_path / "evaluations").iterdir()
    assert json.loads(file.read_text())["score"] == report["score"]


def test_a_failing_question_is_shown_with_its_reason(
    service: EvaluationService, model: FakeModel
) -> None:
    def fail_once(prompt: str) -> dict[str, Any]:
        if "painted blue" in prompt:
            raise RuntimeError("No luck")
        return echo_question(prompt)

    model.on("standalone_question", fail_once)
    events = asyncio.run(collect(service))
    failed = next(event["row"] for event in events[1:-1] if event["row"]["id"] == "paint")
    assert failed["failed"] and failed["score"] == 0
    assert "No luck" in failed["feedback"]
    assert failed["stages"]


def test_leaving_stops_the_run_and_keeps_nothing(
    service: EvaluationService, model: FakeModel
) -> None:
    go_on = threading.Event()

    def wait(prompt: str) -> dict[str, Any]:
        go_on.wait(timeout=5)
        return echo_question(prompt)

    model.on("standalone_question", wait)

    async def leave() -> None:
        events = service.run(PLAN)
        assert (await anext(events))["type"] == "started"
        with pytest.raises(EvaluationBusyError):
            service.check(PLAN)
        asyncio.get_running_loop().call_later(0.1, go_on.set)
        await events.aclose()
        service.check(PLAN)  # The next one may start.

    asyncio.run(leave())
    assert service.overview()["reports"] == []


def test_the_overview_tells_what_a_run_may_cost(service: EvaluationService) -> None:
    overview = service.overview()
    assert overview["workflows"] == [{"name": "standard", "calls": [2, 2]}]
    assert overview["groups"]["all"] == {"single": 3}


def test_the_search_is_scored_without_a_model(service: EvaluationService, model: FakeModel) -> None:
    (row,) = service.search_scores(2)
    assert (row["kind"], row["questions"], row["recall"]) == ("single", 3, 1.0)
    assert model.prompts == []


def test_the_addresses_of_the_page(service: EvaluationService) -> None:
    app = create_web_app({"standard": object()}, "standard", evaluation=service)  # type: ignore[dict-item]
    web = TestClient(app, base_url="http://localhost")
    assert web.get("/api/evaluation").json()["can_search"] is True
    assert web.get("/api/evaluation/search?limit=2").json()[0]["recall"] == 1.0
    assert web.get("/api/evaluation/search?limit=0").status_code == 400
    assert web.get("/api/evaluation/reports/nothing").status_code == 404

    body = {"workflow": "standard", "part": "all"}
    response = web.post("/api/evaluation/run", json=body)
    lines = [json.loads(line) for line in response.text.splitlines()]
    assert [line["type"] for line in lines] == ["started", "row", "row", "row", "finished"]
    assert web.get(f"/api/evaluation/reports/{lines[-1]['id']}").json()["questions"] == 3

    for wrong in ({"workflow": "magic"}, {"kind": "conflict"}, {"part": "none"}):
        assert web.post("/api/evaluation/run", json=body | wrong).status_code == 400
    plain = {"content-type": "text/plain"}
    refused = web.post("/api/evaluation/run", content=json.dumps(body), headers=plain)
    assert refused.status_code == 415  # Another website must not be able to start one.
