"""The whole system from the outside: real commands, a real server and a real browser.

`uv run pytest -m e2e` replaces only the `claude` program, so it is free and works offline.
`uv run pytest -m e2e --real-claude` asks the real model, with about 25 calls.
"""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest
from playwright.sync_api import Browser, Error, Locator, Page, expect, sync_playwright

pytestmark = pytest.mark.e2e

TESTS = Path(__file__).parent
RAG = Path(sys.executable).with_name("rag")
TWO_HOPS = (
    "What is the name of the person who must allow someone to open a generator's engine block?"
)
ANSWER_TIMEOUT = 120_000


@dataclass(frozen=True)
class Project:
    """A folder with the handbook, and the environment to run `rag` in."""

    folder: Path
    environment: dict[str, str]

    def run(self, *arguments: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [RAG, *arguments],
            cwd=self.folder,
            env=self.environment,
            capture_output=True,
            text=True,
            timeout=120,
        )


@pytest.fixture(scope="module")
def real_claude(request: pytest.FixtureRequest) -> bool:
    return bool(request.config.getoption("--real-claude"))


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory, real_claude: bool) -> Project:
    folder = tmp_path_factory.mktemp("project")
    shutil.copytree(TESTS.parent / "data/handbook", folder / "data/handbook")
    # A cache of its own. Otherwise the stand-in's replies would later be served as Claude's.
    environment = os.environ | {"DSPY_CACHEDIR": str(folder / "cache")}
    if not real_claude:
        program = folder / "bin/claude"
        program.parent.mkdir()
        program.write_text(
            "#!/bin/sh\n"
            f'printf x >> "{folder}/calls.txt"\n'  # One letter per call, so tests can count them.
            f'exec "{sys.executable}" "{TESTS}/fake_claude.py" "$@"\n'
        )
        program.chmod(0o755)
        environment["PATH"] = f"{program.parent}{os.pathsep}{environment['PATH']}"
    project = Project(folder, environment)
    ingest = project.run("ingest")
    assert "16 added" in ingest.stdout, ingest.stderr
    return project


@pytest.fixture(scope="module")
def address(project: Project) -> Iterator[str]:
    """Runs `rag serve` on a free port for all tests in this file."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    log = project.folder / "server.log"
    with log.open("w") as output:
        server = subprocess.Popen(
            [RAG, "serve", "--port", str(port)],
            cwd=project.folder,
            env=project.environment,
            stdout=output,
            stderr=subprocess.STDOUT,
        )
    try:
        url = f"http://localhost:{port}"
        _wait_until_ready(url, server, log)
        yield url
    finally:
        server.terminate()
        server.wait(timeout=20)


def _wait_until_ready(url: str, server: subprocess.Popen[bytes], log: Path) -> None:
    for _ in range(300):
        assert server.poll() is None, f"The server stopped:\n{log.read_text()}"
        try:
            urllib.request.urlopen(url, timeout=1).close()
            return
        except (urllib.error.URLError, TimeoutError):
            time.sleep(0.1)
    raise AssertionError(f"The server did not start:\n{log.read_text()}")


@pytest.fixture(scope="module")
def browser() -> Iterator[Browser]:
    with sync_playwright() as playwright:
        try:
            browser = playwright.chromium.launch()
        except Error:  # Playwright's own browser is not installed, so try the system's Chrome.
            try:
                browser = playwright.chromium.launch(channel="chrome")
            except Error as error:
                pytest.fail(f"No browser. Run `uv run playwright install chromium`.\n{error}")
        yield browser
        browser.close()


@pytest.fixture
def page(browser: Browser, address: str) -> Iterator[Page]:
    page = browser.new_page()
    problems: list[str] = []
    page.on("pageerror", lambda error: problems.append(str(error)))
    page.goto(address)
    yield page
    page.close()
    assert problems == [], "The page raised JavaScript errors"


def ask(page: Page, question: str, workflow: str = "multi-hop") -> Locator:
    """Type a question, send it, and return its part of the page."""
    page.get_by_label("Workflow").select_option(workflow)
    page.get_by_label("Question").fill(question)
    page.get_by_role("button", name="Ask").click()
    return page.locator("article").last


def finished(exchange: Locator) -> Locator:
    """Wait for the answer, then return the element that holds it. Fails at once on an error."""
    summary = exchange.locator("summary")
    expect(summary).not_to_have_text("Working…", timeout=ANSWER_TIMEOUT)
    assert (summary.text_content() or "").startswith("Done:"), exchange.inner_text()
    return exchange.locator(".answer")


@pytest.mark.parametrize("workflow", ["multi-hop", "agent"])
def test_two_documents_are_combined_and_cited(page: Page, workflow: str) -> None:
    exchange = ask(page, TWO_HOPS, workflow)
    expect(finished(exchange)).to_contain_text("Ilse Marten")
    sources = exchange.locator(".sources")
    expect(sources).to_contain_text("Backup Generators > Repairs")
    expect(sources).to_contain_text("Station Roles > Who holds which role")
    expect(exchange.locator("details li").first).to_have_text("Reading the question")
    # Each marker in the text leads to its entry in the list of sources.
    target = exchange.locator("a.marker").first.get_attribute("href")
    assert target and exchange.locator(target).count() == 1


@pytest.mark.parametrize("workflow", ["standard", "two-pass"])
def test_one_search_is_enough_for_a_simple_question(page: Page, workflow: str) -> None:
    exchange = ask(page, "How thick must the ice runway be?", workflow)
    expect(finished(exchange)).to_contain_text("1.2")
    expect(exchange.locator(".sources")).to_contain_text("Supply Flights > Runway")


def test_a_follow_up_uses_the_conversation_until_it_is_reset(page: Page) -> None:
    finished(ask(page, TWO_HOPS))
    expect(finished(ask(page, "And who is the deputy?"))).to_contain_text("Tomas Reuben")
    page.get_by_role("button", name="New conversation").click()
    expect(page.locator("article")).to_have_count(0)
    expect(page.get_by_text("for example")).to_be_visible()


def test_an_example_can_be_clicked_and_the_answer_stays_in_view(page: Page) -> None:
    page.set_viewport_size({"width": 390, "height": 420})
    page.get_by_role("button", name="How thick must the ice runway be?").click()
    exchange = page.locator("article").last
    finished(exchange)
    expect(page.get_by_text("for example")).to_be_hidden()
    expect(exchange.locator(".sources li").last).to_be_in_viewport()


def test_the_command_line_answers_too(project: Project) -> None:
    result = project.run("ask", TWO_HOPS, "-w", "multi-hop")
    assert result.returncode == 0, result.stderr
    assert "Ilse Marten" in result.stdout
    assert "Station Roles > Who holds which role" in result.stdout


# The tests below depend on rules of the stand-in, so they cannot run with the real model.


@pytest.fixture
def stand_in(real_claude: bool) -> None:
    if real_claude:
        pytest.skip("needs the stand-in for Claude")


@pytest.mark.usefixtures("stand_in")
def test_an_invented_marker_disappears_from_the_answer(page: Page) -> None:
    exchange = ask(page, "How thick must the ice runway be?", "standard")
    expect(finished(exchange)).to_have_text("At least 1.2 metres [1].")
    expect(exchange).to_contain_text("Removed markers without a passage: 99")


@pytest.mark.usefixtures("stand_in")
def test_a_failure_is_shown_and_the_next_question_works(page: Page) -> None:
    exchange = ask(page, "Please log me out", "standard")
    alert = exchange.get_by_role("alert")
    expect(alert).to_contain_text("Please run /login")
    expect(alert).to_have_css("white-space-collapse", "preserve")  # DSPy's advice is a list.
    expect(finished(ask(page, "How thick is the runway?", "standard"))).to_contain_text("1.2")


@pytest.mark.usefixtures("stand_in")
def test_leaving_in_the_middle_stops_the_model_calls(page: Page, project: Project) -> None:
    calls, log = project.folder / "calls.txt", project.folder / "server.log"
    calls_before, log_before = len(calls.read_text()), len(log.read_text())
    ask(page, TWO_HOPS + " Please take your time.")  # Five calls of at least one second each.
    expect(page.locator("details li").first).to_be_visible()
    page.reload()
    time.sleep(4)
    assert len(calls.read_text()) - calls_before <= 2
    expect(finished(ask(page, "How thick is the runway now?", "standard"))).to_contain_text("1.2")
    assert "Traceback" not in log.read_text()[log_before:]


def test_serving_without_an_index_explains_what_to_do(tmp_path: Path, project: Project) -> None:
    result = Project(tmp_path, project.environment).run("serve")
    assert result.returncode == 1
    assert "rag ingest" in result.stderr
    assert "Traceback" not in result.stderr
