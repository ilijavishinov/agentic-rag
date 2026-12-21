"""The web server with a scripted assistant: no model, no browser, no network."""

import json
from collections.abc import AsyncIterator, Sequence
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pytest
from starlette.testclient import TestClient

from agentic_rag.assistant import Event, Finished, Progress, StageChanged, Token
from agentic_rag.domain import Answer, Citation, Reader, Turn
from agentic_rag.tracing import Trace, TraceStore
from agentic_rag.web import create_web_app

ANSWER = Answer("Bleu céleste [1].", (Citation(1, "a#0", "a", "A > B"),), (9,), ("colour",))


class ScriptedAssistant:
    def __init__(self, *events: Event | Exception) -> None:
        self._events = events
        self.asked: list[tuple[str, tuple[Turn, ...], Reader | None]] = []

    async def stream(
        self, question: str, history: Sequence[Turn] = (), reader: Reader | None = None
    ) -> AsyncIterator[Event]:
        self.asked.append((question, tuple(history), reader))
        for event in self._events:
            if isinstance(event, Exception):
                raise event
            yield event


def client(assistant: ScriptedAssistant | None = None, host: str = "localhost") -> TestClient:
    assistants: Any = {"standard": assistant or ScriptedAssistant(), "agent": ScriptedAssistant()}
    return TestClient(create_web_app(assistants, "agent"), base_url=f"http://{host}")


def ask(web: TestClient, **body: Any) -> list[dict[str, Any]]:
    response = web.post("/api/ask", json={"question": "q", "workflow": "standard"} | body)
    assert response.status_code == 200, response.text
    return [json.loads(line) for line in response.text.splitlines()]


def test_the_page_and_the_workflows_are_served() -> None:
    page = client().get("/")
    assert page.headers["content-type"].startswith("text/html")
    assert "/api/ask" in page.text
    assert client().get("/api/workflows").json() == {
        "names": ["standard", "agent"],
        "default": "agent",
        "roles": [],
    }


def test_every_event_becomes_one_line() -> None:
    stage = {"id": 1, "technique": "search"}
    progress, changed, token, finished = ask(
        client(
            ScriptedAssistant(
                Progress("Searching"), StageChanged(stage), Token("Bl\nue"), Finished(ANSWER, "t1")
            )
        )
    )
    assert changed == {"type": "stage", "stage": stage}
    assert finished["trace_id"] == "t1"
    assert progress == {"type": "progress", "message": "Searching"}
    assert token == {"type": "token", "text": "Bl\nue"}
    assert finished["answer"]["text"] == "Bleu céleste [1]."
    assert finished["answer"]["citations"][0]["source"] == "A > B"
    assert finished["answer"]["rejected_markers"] == [9]


def test_the_conversation_reaches_the_assistant() -> None:
    assistant = ScriptedAssistant(Finished(ANSWER))
    ask(client(assistant), question="  And now? ", history=[{"question": "a", "answer": "b"}])
    assert assistant.asked == [("And now?", (Turn("a", "b"),), Reader())]


def test_the_chosen_reader_reaches_the_assistant() -> None:
    assistant = ScriptedAssistant(Finished(ANSWER))
    ask(client(assistant), roles=["medical"], on="2024-06-01")
    assert assistant.asked[0][2] == Reader(frozenset({"medical"}), date(2024, 6, 1))


def test_a_failure_is_the_last_line() -> None:
    lines = ask(client(ScriptedAssistant(Progress("Searching"), RuntimeError("No luck"))))
    assert [line["type"] for line in lines] == ["progress", "error"]
    assert lines[-1]["message"] == "No luck"


@pytest.mark.parametrize("body", [{"question": "  "}, {"workflow": "magic"}, {"history": [1]}])
def test_bad_requests_are_explained(body: dict[str, Any]) -> None:
    response = client().post("/api/ask", json={"question": "q", "workflow": "standard"} | body)
    assert response.status_code == 400
    assert response.json()["error"]


def test_other_websites_cannot_ask() -> None:
    """Every question costs the owner something, so only the page itself may send one."""
    assistant = ScriptedAssistant(Finished(ANSWER))
    body = json.dumps({"question": "q", "workflow": "standard"})
    plain = client(assistant).post("/api/ask", content=body, headers={"content-type": "text/plain"})
    assert plain.status_code == 415
    rebound = client(assistant, host="evil.example").post("/api/ask", json=json.loads(body))
    assert rebound.status_code == 400
    assert assistant.asked == []


def test_feedback_is_stored_with_its_trace(tmp_path: Path) -> None:
    traces = TraceStore(tmp_path / "traces.db")
    traces.save(Trace("t1", datetime.now(), "standard", "q", "a", True, []))
    assistants: Any = {"standard": ScriptedAssistant()}
    app = create_web_app(assistants, "standard", traces=traces, roles=["medical"])
    web = TestClient(app, base_url="http://localhost")
    assert web.get("/api/workflows").json()["roles"] == ["medical"]

    body = {"trace_id": "t1", "helpful": False, "comment": " Too old "}
    assert web.post("/api/feedback", json=body).status_code == 204
    trace = traces.get("t1")
    assert trace is not None and (trace.helpful, trace.comment) == (False, "Too old")

    assert web.post("/api/feedback", json=body | {"trace_id": "t2"}).status_code == 404
    assert web.post("/api/feedback", json={"trace_id": "t1"}).status_code == 400
    plain = {"content-type": "text/plain"}
    assert web.post("/api/feedback", content="{}", headers=plain).status_code == 415


def test_an_unknown_default_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown default"):
        create_web_app({}, "standard")
