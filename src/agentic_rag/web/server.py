"""The web server: pages for asking, evaluating and earlier answers, and the data behind them.

The server remembers nothing between requests. The page keeps the conversation and sends it
along with each question.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncGenerator, AsyncIterator, Mapping, Sequence
from contextlib import aclosing
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Annotated, Any

from pydantic import BaseModel, StringConstraints, ValidationError
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from agentic_rag.assistant import Assistant, Event, Finished, Progress, StageChanged, Token
from agentic_rag.domain import Reader, Turn
from agentic_rag.evaluation import EvaluationBusyError, EvaluationPlan, EvaluationService
from agentic_rag.tracing import Trace, TraceStore

logger = logging.getLogger(__name__)

_FOLDER = Path(__file__).parent
_FILES = {
    "/": "page.html",
    "/evaluation": "evaluation.html",
    "/history": "history.html",
    "/style.css": "style.css",
    "/trace.js": "trace.js",
}
_LOCAL_NAMES = ["localhost", "127.0.0.1"]


class AskRequest(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    workflow: str
    history: tuple[Turn, ...] = ()
    roles: frozenset[str] = frozenset()
    """Who is asking. The page lets everybody choose, to show what the filter does. A real server
    must take the roles from the login and never from the request."""
    on: date | None = None

    @property
    def reader(self) -> Reader:
        return Reader(self.roles, self.on)


class FeedbackRequest(BaseModel):
    trace_id: str
    helpful: bool
    comment: Annotated[str, StringConstraints(strip_whitespace=True, max_length=2000)] = ""


def create_web_app(
    assistants: Mapping[str, Assistant],
    default: str,
    *,
    traces: TraceStore | None = None,
    roles: Sequence[str] = (),
    evaluation: EvaluationService | None = None,
) -> Starlette:
    """Build the server. `assistants` maps the name of each workflow to its assistant.

    `traces` receives the feedback, `roles` are offered on the page, and `evaluation` fills the
    second page.
    """
    if default not in assistants:
        raise ValueError(f"Unknown default workflow {default!r}")

    async def file(request: Request) -> Response:
        # Without this header, a browser may go on using an old script after an update.
        name = _FILES[request.url.path]
        return FileResponse(_FOLDER / name, headers={"Cache-Control": "no-cache"})

    async def workflows(request: Request) -> Response:
        return JSONResponse({"names": list(assistants), "default": default, "roles": list(roles)})

    async def ask(request: Request) -> Response:
        body = await _parse(request, AskRequest)
        if isinstance(body, Response):
            return body
        assistant = assistants.get(body.workflow)
        if assistant is None:
            message = f"Unknown workflow {body.workflow!r}. Available: {list(assistants)}"
            return JSONResponse({"error": message}, status_code=400)
        return StreamingResponse(
            _as_lines(_answer_events(assistant, body), "Answering failed"),
            media_type="application/x-ndjson",
        )

    async def feedback(request: Request) -> Response:
        body = await _parse(request, FeedbackRequest)
        if isinstance(body, Response):
            return body
        if traces is None or not traces.rate(body.trace_id, body.helpful, body.comment):
            return JSONResponse({"error": "There is no such answer"}, status_code=404)
        return Response(status_code=204)

    return Starlette(
        routes=[
            *(Route(path, file) for path in _FILES),
            Route("/api/workflows", workflows),
            Route("/api/ask", ask, methods=["POST"]),
            Route("/api/feedback", feedback, methods=["POST"]),
            *_history_routes(traces),
            *_evaluation_routes(evaluation),
        ],
        # Refuses requests for other host names, which a website can point at 127.0.0.1.
        middleware=[Middleware(TrustedHostMiddleware, allowed_hosts=_LOCAL_NAMES)],
    )


def _history_routes(traces: TraceStore | None) -> list[Route]:
    """Earlier answers. Shows all of them, whoever asked, because the computer has one owner."""

    def to_json(trace: Trace) -> dict[str, Any]:
        path = traces.path(trace.id) if traces else None
        return asdict(trace) | {"asked_at": trace.asked_at.isoformat(), "file": str(path or "")}

    async def recent(request: Request) -> Response:
        limit = request.query_params.get("limit", "100")
        if not limit.isdecimal():
            return JSONResponse({"error": "The limit must be a number"}, status_code=400)
        found = await asyncio.to_thread(traces.recent, int(limit)) if traces else []
        return JSONResponse([to_json(trace) | {"stages": None} for trace in found])

    async def one(request: Request) -> Response:
        trace = traces.get(request.path_params["id"]) if traces else None
        if trace is None:
            return JSONResponse({"error": "There is no such trace"}, status_code=404)
        return JSONResponse(to_json(trace))

    return [Route("/api/traces", recent), Route("/api/traces/{id}", one)]


def _evaluation_routes(evaluation: EvaluationService | None) -> list[Route]:
    if evaluation is None:

        async def missing(request: Request) -> Response:
            return JSONResponse({"error": "There is no question set to evaluate"}, status_code=404)

        return [Route("/api/evaluation", missing)]

    async def overview(request: Request) -> Response:
        return JSONResponse(evaluation.overview())

    async def report(request: Request) -> Response:
        found = evaluation.report(request.path_params["id"])
        if found is None:
            return JSONResponse({"error": "There is no such report"}, status_code=404)
        return JSONResponse(found)

    async def search(request: Request) -> Response:
        limit = request.query_params.get("limit", "10")
        if not limit.isdecimal() or not 1 <= int(limit) <= 50:
            return JSONResponse({"error": "The limit must be from 1 to 50"}, status_code=400)
        return JSONResponse(await asyncio.to_thread(evaluation.search_scores, int(limit)))

    async def run(request: Request) -> Response:
        plan = await _parse(request, EvaluationPlan)
        if isinstance(plan, Response):
            return plan
        try:
            evaluation.check(plan)
        except EvaluationBusyError as error:
            return JSONResponse({"error": str(error)}, status_code=409)
        except ValueError as error:
            return JSONResponse({"error": str(error)}, status_code=400)
        lines = _as_lines(evaluation.run(plan), "Evaluating failed")
        return StreamingResponse(lines, media_type="application/x-ndjson")

    return [
        Route("/api/evaluation", overview),
        Route("/api/evaluation/search", search),
        Route("/api/evaluation/reports/{id}", report),
        Route("/api/evaluation/run", run, methods=["POST"]),
    ]


async def _parse[Body: BaseModel](request: Request, model: type[Body]) -> Body | Response:
    """The request body, or the response that says what is wrong with it."""
    # Other websites can make a browser send plain text to localhost, but not JSON. Without this
    # check, any open page could spend the owner's Claude plan.
    if request.headers.get("content-type", "").split(";")[0] != "application/json":
        return JSONResponse({"error": "Send the request as JSON"}, status_code=415)
    try:
        return model.model_validate_json(await request.body())
    except ValidationError as error:
        return JSONResponse({"error": str(error)}, status_code=400)


async def _answer_events(assistant: Assistant, body: AskRequest) -> AsyncGenerator[dict[str, Any]]:
    async with aclosing(assistant.stream(body.question, body.history, body.reader)) as events:
        async for event in events:
            yield _to_json(event)


async def _as_lines(source: AsyncGenerator[dict[str, Any]], problem: str) -> AsyncIterator[str]:
    """One JSON object per line. A failure is the last line, because the status is already sent."""
    try:
        # Closing the stream at once, when the browser leaves, ends the work behind it.
        async with aclosing(source) as events:
            async for event in events:
                yield json.dumps(event, ensure_ascii=False) + "\n"
    except Exception as error:
        logger.exception(problem)
        message = str(error) or type(error).__name__
        yield json.dumps({"type": "error", "message": message}, ensure_ascii=False) + "\n"


def _to_json(event: Event) -> dict[str, Any]:
    match event:
        case Progress(message):
            return {"type": "progress", "message": message}
        case Token(text):
            return {"type": "token", "text": text}
        case StageChanged(stage):
            return {"type": "stage", "stage": stage}
        case Finished(answer, trace_id):
            return {"type": "finished", "answer": asdict(answer), "trace_id": trace_id}
