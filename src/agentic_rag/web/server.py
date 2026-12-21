"""The web server: one page, and one address that streams an answer.

The server remembers nothing between requests. The page keeps the conversation and sends it
along with each question.
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator, Mapping
from contextlib import aclosing
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any

from pydantic import BaseModel, StringConstraints, ValidationError
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from agentic_rag.assistant import Assistant, Event, Finished, Progress, Token
from agentic_rag.domain import Turn

logger = logging.getLogger(__name__)

_PAGE = Path(__file__).with_name("page.html")
_LOCAL_NAMES = ["localhost", "127.0.0.1"]


class AskRequest(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    workflow: str
    history: tuple[Turn, ...] = ()


def create_web_app(assistants: Mapping[str, Assistant], default: str) -> Starlette:
    """Build the server. `assistants` maps the name of each workflow to its assistant."""
    if default not in assistants:
        raise ValueError(f"Unknown default workflow {default!r}")

    async def page(request: Request) -> Response:
        return FileResponse(_PAGE)

    async def workflows(request: Request) -> Response:
        return JSONResponse({"names": list(assistants), "default": default})

    async def ask(request: Request) -> Response:
        # Other websites can make a browser send plain text to localhost, but not JSON. Without
        # this check, any open page could spend the owner's Claude plan.
        if request.headers.get("content-type", "").split(";")[0] != "application/json":
            return JSONResponse({"error": "Send the question as JSON"}, status_code=415)
        try:
            body = AskRequest.model_validate_json(await request.body())
        except ValidationError as error:
            return JSONResponse({"error": str(error)}, status_code=400)
        assistant = assistants.get(body.workflow)
        if assistant is None:
            message = f"Unknown workflow {body.workflow!r}. Available: {list(assistants)}"
            return JSONResponse({"error": message}, status_code=400)
        return StreamingResponse(_lines(assistant, body), media_type="application/x-ndjson")

    return Starlette(
        routes=[
            Route("/", page),
            Route("/api/workflows", workflows),
            Route("/api/ask", ask, methods=["POST"]),
        ],
        # Refuses requests for other host names, which a website can point at 127.0.0.1.
        middleware=[Middleware(TrustedHostMiddleware, allowed_hosts=_LOCAL_NAMES)],
    )


async def _lines(assistant: Assistant, body: AskRequest) -> AsyncIterator[str]:
    """One JSON object per line. A failure is the last line, because the status is already sent."""
    try:
        # Closing the stream at once, when the browser leaves, ends the workflow behind it.
        async with aclosing(assistant.stream(body.question, body.history)) as events:
            async for event in events:
                yield json.dumps(_to_json(event), ensure_ascii=False) + "\n"
    except Exception as error:
        logger.exception("Answering failed")
        message = str(error) or type(error).__name__
        yield json.dumps({"type": "error", "message": message}, ensure_ascii=False) + "\n"


def _to_json(event: Event) -> dict[str, Any]:
    match event:
        case Progress(message):
            return {"type": "progress", "message": message}
        case Token(text):
            return {"type": "token", "text": text}
        case Finished(answer):
            return {"type": "finished", "answer": asdict(answer)}
