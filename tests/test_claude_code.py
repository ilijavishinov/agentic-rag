"""Runs the real engine against a small program that pretends to be Claude Code."""

import json
import stat
import sys
import tempfile
from pathlib import Path
from threading import Event
from typing import Any

import dspy
import pytest
from dspy.lm15 import (
    AuthError,
    InvalidRequestError,
    Message,
    RateLimitError,
    Request,
    ServerError,
    TransportError,
)

from agentic_rag.llm import CallLedger, ClaudeCodeEngine, ClaudeCodeOptions
from agentic_rag.llm.claude_code import render_request
from agentic_rag.stopping import stopped_by

FAKE_PROGRAM = """#!{python}
import json, pathlib, sys, time
here = pathlib.Path(__file__).parent
call = dict(args=sys.argv[1:], stdin=sys.stdin.read(), folder=str(pathlib.Path.cwd()))
(here / "call.json").write_text(json.dumps(call))
for line in (here / "output.txt").read_text().splitlines():
    if line == "SLEEP":
        time.sleep(30)
    print(line, flush=True)
sys.exit(int((here / "exit_code.txt").read_text()))
"""


class FakeClaude:
    def __init__(self, folder: Path) -> None:
        self._folder = folder
        self.path = folder / "claude"
        self.path.write_text(FAKE_PROGRAM.format(python=sys.executable))
        self.path.chmod(self.path.stat().st_mode | stat.S_IEXEC)

    def prints(self, *lines: dict[str, Any] | str, exit_code: int = 0) -> None:
        texts = [line if isinstance(line, str) else json.dumps(line) for line in lines]
        (self._folder / "output.txt").write_text("\n".join(texts))
        (self._folder / "exit_code.txt").write_text(str(exit_code))

    @property
    def call(self) -> dict[str, Any]:
        return dict(json.loads((self._folder / "call.json").read_text()))


def result(text: str = "Hello", **changes: Any) -> dict[str, Any]:
    usage = {
        "input_tokens": 10,
        "cache_read_input_tokens": 5,
        "cache_creation_input_tokens": 100,
        "output_tokens": 7,
    }
    return {
        "type": "result",
        "is_error": False,
        "result": text,
        "stop_reason": "end_turn",
        "total_cost_usd": 0.002,
        "usage": usage,
        **changes,
    }


def delta(text: str) -> dict[str, Any]:
    event = {"type": "content_block_delta", "delta": {"type": "text_delta", "text": text}}
    return {"type": "stream_event", "event": event}


REQUEST = Request(model="claude-code/low/some-model", system="Be kind", messages=Message.user("Hi"))


@pytest.fixture
def claude(tmp_path: Path) -> FakeClaude:
    return FakeClaude(tmp_path)


@pytest.fixture
def ledger() -> CallLedger:
    return CallLedger()


@pytest.fixture
def engine(claude: FakeClaude, ledger: CallLedger) -> ClaudeCodeEngine:
    options = ClaudeCodeOptions(effort="medium", timeout_seconds=5, executable=str(claude.path))
    return ClaudeCodeEngine(options, ledger)


def test_a_request_becomes_a_plain_model_call(
    claude: FakeClaude, engine: ClaudeCodeEngine, ledger: CallLedger
) -> None:
    claude.prints(result())
    response = engine.complete(REQUEST)

    assert response.message.parts[0].text == "Hello"
    assert (response.usage.input_tokens, response.usage.output_tokens) == (115, 7)
    assert ledger.records[0].cost_usd == 0.002

    arguments = claude.call["args"]
    assert claude.call["stdin"] == "Hi"
    for flag, value in {
        "--model": "some-model",
        "--effort": "medium",
        "--system-prompt": "Be kind",
        "--tools": "",
        "--setting-sources": "",
    }.items():
        assert arguments[arguments.index(flag) + 1] == value


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (401, AuthError),
        (404, InvalidRequestError),
        (429, RateLimitError),
        (529, ServerError),
    ],
)
def test_failures_become_errors_that_dspy_understands(
    claude: FakeClaude, engine: ClaudeCodeEngine, status: int, expected: type[Exception]
) -> None:
    claude.prints(result("No luck", is_error=True, api_error_status=status), exit_code=1)
    with pytest.raises(expected, match="No luck"):
        engine.complete(REQUEST)
    with pytest.raises(expected, match="No luck"):
        list(engine.stream(REQUEST))


def test_a_crash_without_a_result_is_reported(claude: FakeClaude, engine: ClaudeCodeEngine) -> None:
    claude.prints("not json", exit_code=3)
    with pytest.raises(TransportError, match="exit code 3"):
        engine.complete(REQUEST)
    with pytest.raises(TransportError, match="exit code 3"):
        list(engine.stream(REQUEST))


def test_streaming_yields_text_as_it_arrives(
    claude: FakeClaude, engine: ClaudeCodeEngine, ledger: CallLedger
) -> None:
    claude.prints({"type": "system"}, delta("Hel"), delta("lo"), result())
    start, *deltas, end = engine.stream(REQUEST)
    assert start.type == "start"
    assert [event.delta.text for event in deltas] == ["Hel", "lo"]
    assert end.usage.input_tokens == 115
    assert len(ledger.records) == 1


@pytest.mark.parametrize("streaming", [False, True])
def test_a_hanging_process_is_stopped(claude: FakeClaude, streaming: bool) -> None:
    claude.prints("SLEEP")
    options = ClaudeCodeOptions(timeout_seconds=0.5, executable=str(claude.path))
    engine = ClaudeCodeEngine(options)
    with pytest.raises(TransportError):
        list(engine.stream(REQUEST)) if streaming else engine.complete(REQUEST)


@pytest.mark.parametrize("streaming", [False, True])
def test_a_call_leaves_no_folder_behind(
    claude: FakeClaude, engine: ClaudeCodeEngine, monkeypatch: pytest.MonkeyPatch, streaming: bool
) -> None:
    temporary = claude.path.parent / "temporary"
    temporary.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temporary))
    claude.prints(result())
    list(engine.stream(REQUEST)) if streaming else engine.complete(REQUEST)
    assert Path(claude.call["folder"]).parent == temporary
    assert list(temporary.iterdir()) == []


def test_a_stopped_run_makes_no_more_calls(claude: FakeClaude, engine: ClaudeCodeEngine) -> None:
    claude.prints(delta("Hel"), delta("lo"), result())
    stop = Event()
    with stopped_by(stop):
        events = engine.stream(REQUEST)
        assert [next(events).type, next(events).type] == ["start", "delta"]
        stop.set()
        with pytest.raises(InvalidRequestError, match="stopped"):
            next(events)
        (claude.path.parent / "call.json").unlink()
        with pytest.raises(InvalidRequestError, match="stopped"):
            engine.complete(REQUEST)
        with pytest.raises(InvalidRequestError, match="stopped"):
            next(engine.stream(REQUEST))
    assert not (claude.path.parent / "call.json").exists()


def test_several_messages_become_a_transcript() -> None:
    messages = (Message.user("Q1"), Message.assistant("A1"), Message.user("Q2"))
    system, prompt = render_request(Request(model="m", system="Rules", messages=messages))
    assert system.startswith("Rules\n\n")
    assert "next assistant turn" in system
    assert prompt.index('<turn role="assistant">\nA1') < prompt.index('<turn role="user">\nQ2')


def test_a_missing_program_is_explained() -> None:
    with pytest.raises(FileNotFoundError, match="Install Claude Code"):
        ClaudeCodeEngine(ClaudeCodeOptions(executable="no-such-program"))


def test_it_works_as_a_dspy_model(claude: FakeClaude, engine: ClaudeCodeEngine) -> None:
    claude.prints(result("<answer>\n42\n</answer>"))
    lm = dspy.LM("claude-code/low/m", engine=engine, cache=False)
    with dspy.context(lm=lm, adapter=dspy.XMLAdapter()):
        assert dspy.Predict("question -> answer: int")(question="6 * 7?").answer == 42
