"""A DSPy engine that sends every request through the Claude Code command line.

DSPy builds a `Request`, hands it to an engine and expects a `Response` back. This
engine starts one `claude --print` process per request. It uses your Claude Code
login, so there is no API key to manage, and the usage counts towards your plan.

Claude Code is an agent by default. Here it acts as a plain model: its system prompt
is replaced, and tools, MCP servers, settings files and saved sessions are off.
"""

from __future__ import annotations

import contextlib
import json
import shutil
import subprocess
import tempfile
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Literal

from dspy.lm15 import (
    AuthError,
    InvalidRequestError,
    Message,
    ProviderError,
    RateLimitError,
    Request,
    Response,
    ServerError,
    StreamDeltaEvent,
    StreamEndEvent,
    StreamStartEvent,
    TextDelta,
    TextPart,
    ToolCallPart,
    ToolResultPart,
    TransportError,
    Usage,
)

from agentic_rag.llm.ledger import CallLedger, CallRecord
from agentic_rag.stopping import stop_requested

PROVIDER = "claude-code"

type StreamEvent = StreamStartEvent | StreamDeltaEvent | StreamEndEvent
type FinishReason = Literal["stop", "length", "tool_call", "content_filter", "error"]

_FINISH_REASONS: dict[str, FinishReason] = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "refusal": "content_filter",
}

_TRANSCRIPT_NOTE = (
    "The user message below is a transcript of earlier turns. Write only the next assistant "
    "turn, in the same format as the earlier ones and without <turn> tags."
)


@dataclass(frozen=True, slots=True)
class ClaudeCodeOptions:
    """How to start the command line tool."""

    effort: str = "low"
    timeout_seconds: float = 180.0
    executable: str = "claude"


class ClaudeCodeEngine:
    """Implements DSPy's `Engine` and `StreamingEngine` protocols."""

    # DSPy reads these hints. With all of them off, it asks for tool calls and structured
    # values as plain text and parses the reply itself.
    supports_function_calling = False
    supports_reasoning = False
    supports_response_schema = False

    def __init__(
        self, options: ClaudeCodeOptions | None = None, ledger: CallLedger | None = None
    ) -> None:
        self._options = options or ClaudeCodeOptions()
        self._ledger = ledger or CallLedger()
        executable = shutil.which(self._options.executable)
        if executable is None:
            raise FileNotFoundError(
                f"'{self._options.executable}' was not found. Install Claude Code and log in first."
            )
        self._executable = executable

    def complete(self, request: Request) -> Response:
        """Run one request and wait for the whole reply."""
        _raise_if_stopped()
        system, prompt = render_request(request)
        started = time.perf_counter()
        try:
            with _empty_folder() as folder:
                process = subprocess.run(
                    self._command(request.model, system, streaming=False),
                    input=prompt,
                    capture_output=True,
                    text=True,
                    cwd=folder,
                    timeout=self._options.timeout_seconds,
                )
        except subprocess.TimeoutExpired as error:
            raise TransportError(self._timeout_message()) from error

        result = _parse_json(process.stdout)
        if result is None:
            raise TransportError(_no_result_message(process.returncode, process.stderr))
        _raise_for_error(result)
        usage = self._record(request.model, result, started)
        return Response(
            id=result.get("uuid"),
            model=request.model,
            message=Message.assistant(result.get("result") or ""),
            finish_reason=_finish_reason(result),
            usage=usage,
        )

    def stream(self, request: Request) -> Iterator[StreamEvent]:
        """Run one request and yield the text while it is being written."""
        _raise_if_stopped()
        system, prompt = render_request(request)
        started = time.perf_counter()
        with _empty_folder() as folder, tempfile.TemporaryFile("w+") as errors:
            process = subprocess.Popen(
                self._command(request.model, system, streaming=True),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=errors,
                text=True,
                cwd=folder,
            )
            timer = threading.Timer(self._options.timeout_seconds, process.kill)
            timer.start()
            try:
                assert process.stdin is not None and process.stdout is not None
                with contextlib.suppress(BrokenPipeError), process.stdin:
                    process.stdin.write(prompt)

                yield StreamStartEvent(model=request.model)
                result: dict[str, Any] | None = None
                for line in process.stdout:
                    _raise_if_stopped()
                    event = _parse_json(line)
                    if event is None:
                        continue
                    if text := _text_delta(event):
                        yield StreamDeltaEvent(delta=TextDelta(text=text))
                    elif event.get("type") == "result":
                        result = event

                process.wait()
                if result is None:
                    errors.seek(0)
                    raise TransportError(_no_result_message(process.returncode, errors.read()))
                _raise_for_error(result)
                usage = self._record(request.model, result, started)
                yield StreamEndEvent(finish_reason=_finish_reason(result), usage=usage)
            finally:
                # Also reached when the caller stops reading early.
                timer.cancel()
                process.kill()
                process.wait()
                if process.stdout is not None:
                    process.stdout.close()

    def _command(self, model: str, system: str, *, streaming: bool) -> list[str]:
        output = (
            ["--output-format", "stream-json", "--verbose", "--include-partial-messages"]
            if streaming
            else ["--output-format", "json"]
        )
        return [
            self._executable,
            "--print",
            *output,
            *("--model", model.rsplit("/", maxsplit=1)[-1]),
            *("--effort", self._options.effort),
            *("--system-prompt", system),
            *("--tools", ""),
            *("--setting-sources", ""),
            "--strict-mcp-config",
            "--disable-slash-commands",
            "--no-session-persistence",
        ]

    def _record(self, model: str, result: dict[str, Any], started: float) -> Usage:
        usage = _usage(result)
        self._ledger.add(
            CallRecord(
                model=model,
                seconds=time.perf_counter() - started,
                input_tokens=usage.input_tokens or 0,
                output_tokens=usage.output_tokens or 0,
                cost_usd=float(result.get("total_cost_usd") or 0.0),
            )
        )
        return usage

    def _timeout_message(self) -> str:
        return f"Claude Code did not answer within {self._options.timeout_seconds:.0f} seconds"


def render_request(request: Request) -> tuple[str, str]:
    """Turn a DSPy request into the two texts the command line accepts: system and user.

    One message passes through unchanged. Several messages (the earlier steps
    of an agent) are written out as a transcript.
    """
    system = _system_text(request)
    if len(request.messages) == 1:
        return system, _message_text(request.messages[0])
    turns = [
        f'<turn role="{message.role}">\n{_message_text(message)}\n</turn>'
        for message in request.messages
    ]
    return f"{system}\n\n{_TRANSCRIPT_NOTE}".strip(), "\n\n".join(turns)


def _empty_folder() -> tempfile.TemporaryDirectory[str]:
    """Where Claude Code runs, so that no project instructions can slip into the prompt."""
    return tempfile.TemporaryDirectory(prefix="agentic-rag-")


def _raise_if_stopped() -> None:
    if stop_requested():
        # DSPy does not retry this type of error.
        raise InvalidRequestError("The run was stopped", provider=PROVIDER)


def _system_text(request: Request) -> str:
    if request.system is None or isinstance(request.system, str):
        return request.system or ""
    return "\n".join(part.text for part in request.system if isinstance(part, TextPart))


def _message_text(message: Message) -> str:
    return "\n".join(filter(None, (_part_text(part) for part in message.parts)))


def _part_text(part: Any) -> str:
    match part:
        case TextPart():
            return part.text
        case ToolCallPart():
            return json.dumps({"name": part.name, "args": part.input}, ensure_ascii=False)
        case ToolResultPart():
            content = "\n".join(_part_text(item) for item in part.content)
            return f"Result of {part.name or part.id}:\n{content}"
        case _:
            raise InvalidRequestError(
                f"This engine only sends text, not {type(part).__name__}", provider=PROVIDER
            )


def _parse_json(text: str) -> dict[str, Any] | None:
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def _text_delta(event: dict[str, Any]) -> str:
    if event.get("type") != "stream_event":
        return ""
    delta = event.get("event", {}).get("delta", {})
    return delta.get("text", "") if delta.get("type") == "text_delta" else ""


def _finish_reason(result: dict[str, Any]) -> FinishReason:
    return _FINISH_REASONS.get(result.get("stop_reason") or "", "stop")


def _usage(result: dict[str, Any]) -> Usage:
    counts = result.get("usage") or {}
    cache_read = counts.get("cache_read_input_tokens") or 0
    cache_write = counts.get("cache_creation_input_tokens") or 0
    return Usage(
        input_tokens=(counts.get("input_tokens") or 0) + cache_read + cache_write,
        output_tokens=counts.get("output_tokens") or 0,
        cache_read_tokens=cache_read,
        cache_write_tokens=cache_write,
    )


def _raise_for_error(result: dict[str, Any]) -> None:
    """Translate a failed result into the error type that tells DSPy whether to retry."""
    if not result.get("is_error"):
        return
    status = result.get("api_error_status")
    message = str(result.get("result") or result.get("subtype") or "unknown error")
    error_type: type[ProviderError] = ProviderError
    if status == 429:
        error_type = RateLimitError
    elif status in (401, 403):
        error_type = AuthError
    elif isinstance(status, int) and status >= 500:
        error_type = ServerError
    elif isinstance(status, int) and status >= 400:
        error_type = InvalidRequestError
    raise error_type(message, provider=PROVIDER, status=status)


def _no_result_message(exit_code: int | None, stderr: str) -> str:
    detail = stderr.strip()[-500:] or "no error text"
    return f"Claude Code ended with exit code {exit_code} and no result: {detail}"
