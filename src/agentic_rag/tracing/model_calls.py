"""Reporting every model call, also those that DSPy makes on its own inside an agent."""

from __future__ import annotations

from contextvars import ContextVar
from typing import Any

from dspy.utils.callback import BaseCallback

from agentic_rag.tracing.recorder import Recorder, Stage, current_recorder
from agentic_rag.tracing.techniques import Technique

_open_call: ContextVar[Stage | None] = ContextVar("open_model_call", default=None)


def note_real_request(cost_usd: float) -> None:
    """Called by the engine. A reply from DSPy's cache never gets there, and looks the same."""
    if call := _open_call.get():
        call.note(saved_reply=False, cost_usd=round(cost_usd, 5))


class ModelCallTracer(BaseCallback):  # type: ignore[misc]
    """DSPy tells it about the start and the end of each call, whoever makes it."""

    def __init__(self) -> None:
        self._open: dict[str, tuple[Recorder, Stage]] = {}

    def on_lm_start(self, call_id: str, instance: Any, inputs: dict[str, Any]) -> None:
        recorder = current_recorder()
        if recorder is None:
            return
        name = str(getattr(instance, "model", "model"))
        effort = name.split("/")[-2] if name.count("/") >= 2 else ""
        title = name.split("/")[-1] + (f", {effort} effort" if effort else "")
        call = Stage(Technique.MODEL_CALL, title)
        call.note(effort=effort, saved_reply=True, prompt=_prompt(inputs.get("prompt")))
        recorder.begin(call)
        _open_call.set(call)
        self._open[call_id] = (recorder, call)

    def on_lm_end(
        self, call_id: str, outputs: Any | None, exception: BaseException | None = None
    ) -> None:
        recorder, call = self._open.pop(call_id, (None, None))
        _open_call.set(None)
        if recorder is None or call is None:
            return
        usage = getattr(outputs, "usage", None)
        tokens = (getattr(usage, "input_tokens", 0) or 0, getattr(usage, "output_tokens", 0) or 0)
        call.note(
            f"{tokens[0]:,} tokens in, {tokens[1]:,} out"
            + (", saved reply" if call.details["saved_reply"] else ""),
            reply=str(getattr(outputs, "text", "") or ""),
            tokens_in=tokens[0],
            tokens_out=tokens[1],
        )
        recorder.end(call, exception)


def _prompt(request: Any) -> str:
    """The request as one text. Unknown forms are shown as they are."""
    messages = getattr(request, "messages", None)
    if messages is None:
        return str(request or "")
    system = getattr(request, "system", None)
    parts = [f"SYSTEM\n{system}"] if isinstance(system, str) and system else []
    parts += [f"{message.role.upper()}\n{message.text}" for message in messages]
    return "\n\n".join(parts)
