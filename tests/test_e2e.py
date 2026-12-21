"""The whole system from the outside: real commands, a real server and a real browser.

`uv run pytest -m e2e` replaces only the `claude` program, so it is free and works offline.
`uv run pytest -m e2e --real-claude` asks the real model, with about 25 calls.
"""

from __future__ import annotations

import os
import re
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
    shutil.copy(TESTS.parent / "data/questions.json", folder / "data")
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
    assert "36 added" in ingest.stdout, ingest.stderr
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
    page.get_by_role("button", name=TWO_HOPS).click()
    exchange = page.locator("article").last
    finished(exchange)
    expect(page.get_by_text("for example")).to_be_hidden()
    expect(exchange.locator(".sources li").last).to_be_in_viewport()


def test_the_panel_shows_every_technique_and_model_call(page: Page) -> None:
    finished(ask(page, TWO_HOPS))
    panel = page.get_by_label("How the answer was made")
    for name in (
        "Conversational rewriting",
        "Query planning",
        "Access and date filter",
        "BM25 keyword search",
        "Vector search",
        "Rank fusion",
        "Evidence check",
        "Context budget and order",
        "Answer generation",
        "Citation check",
        "Model call",
    ):
        expect(panel.get_by_text(name, exact=True).first).to_be_visible()
    expect(panel.locator(".running")).to_have_count(0)
    expect(panel.locator("h3 + p")).to_contain_text("model calls")
    # A click opens the details: what the technique is for, and what went in and came out.
    call = panel.locator(".stage", has_text="Model call").last
    call.locator("summary").first.click()
    expect(call).to_contain_text("One request to Claude")
    expect(call.locator("pre").first).to_contain_text("engine block")


def test_a_contradiction_is_pointed_out(page: Page) -> None:
    exchange = ask(page, "For how many days does the food in the refuge hut last?", "standard")
    finished(exchange)
    expect(exchange.locator(".note")).to_contain_text("The sources disagree")
    expect(exchange.locator(".sources")).to_contain_text("Emergency Levels > Red")
    expect(exchange.locator(".sources")).to_contain_text("Refuge Hut > Supplies")


def test_the_panel_can_go_back_to_an_earlier_answer(page: Page) -> None:
    first = ask(page, "How thick must the ice runway be?", "standard")
    finished(first)
    finished(ask(page, "Is the runway thick enough?", "standard"))
    title = page.locator("#trace h3")
    expect(title).to_have_text("Is the runway thick enough?")
    page.locator("article").first.get_by_role("button", name="Show the steps").click()
    expect(title).to_have_text("How thick must the ice runway be?")


def test_the_reader_decides_which_passages_are_searched(page: Page) -> None:
    question = "What is the code of the steel cabinet in the clinic?"
    finished(ask(page, question, "standard"))
    panel = page.locator("#trace")
    expect(panel).not_to_contain_text("Medicine Cabinet")
    page.get_by_label("Asking as").select_option("medical")
    expect(page.get_by_text("Now asking as medical")).to_be_visible()
    finished(ask(page, question, "standard"))
    expect(panel).to_contain_text("Medicine Cabinet > Opening the cabinet")


def test_a_complaint_reaches_the_review(page: Page, project: Project) -> None:
    exchange = ask(page, "How thick must the ice runway be?", "standard")
    finished(exchange)
    exchange.get_by_role("button", name="Not helpful").click()
    exchange.get_by_label("What was wrong?").fill("I wanted the thickness in feet")
    exchange.get_by_label("What was wrong?").press("Enter")
    expect(exchange.get_by_role("status")).to_have_text("Saved")
    for _ in range(50):
        review = project.run("review").stdout
        if "thickness in feet" in review:
            break
        time.sleep(0.1)
    assert "I wanted the thickness in feet" in review


def test_an_earlier_answer_can_be_opened_again(page: Page) -> None:
    finished(ask(page, "How thick must the ice runway be?", "standard"))
    page.get_by_role("link", name="History").click()
    page.get_by_label("Search").fill("ICE RUNWAY")
    entry = page.locator(".entry").first
    entry.locator("summary").click()
    expect(entry).to_contain_text("1.2")
    expect(entry).to_contain_text(re.compile(r"data/traces/.+\.json"))
    entry.get_by_role("button", name="Show the steps").click()
    expect(page.locator("#trace")).to_contain_text("BM25 keyword search")
    page.reload()  # The address now leads to this answer.
    expect(page.locator("#trace")).to_contain_text("BM25 keyword search")
    page.get_by_label("Search").fill("no such words")
    expect(page.locator(".entry")).to_have_count(0)


def test_an_evaluation_runs_live_and_can_be_opened_again(page: Page) -> None:
    page.get_by_role("link", name="Evaluation").click()
    expect(page.locator("#search")).to_contain_text("Contradiction")  # Scored without asking.
    page.get_by_label("Workflow").select_option("standard")
    page.get_by_label("Kind").select_option("single")
    expect(page.locator("#cost")).to_contain_text("3 questions, about 6 model calls")
    page.get_by_role("button", name="Run", exact=True).click()
    expect(page.locator("#title")).to_contain_text("standard, holdout", timeout=ANSWER_TIMEOUT)
    expect(page.locator("#pipeline li")).to_have_count(5)
    expect(page.locator("#rows .entry")).to_have_count(3)
    expect(page.locator("#kinds")).to_contain_text("Single fact")

    runway = page.locator("#rows .entry", has_text="How thick must the ice runway be?")
    # Right, but the stand-in always cites one source that does not exist, which costs points.
    expect(runway).to_contain_text("0.85 partly")
    runway.locator("summary").click()
    runway.get_by_role("button", name="Show the steps").click()
    expect(page.locator("#trace")).to_contain_text("Answer generation")

    page.reload()  # The last report is there without running anything.
    expect(page.locator("#title")).to_contain_text("standard, holdout")
    expect(page.locator("#reports tbody tr")).to_have_count(1)


def test_an_expensive_evaluation_asks_first(page: Page, project: Project) -> None:
    page.get_by_role("link", name="Evaluation").click()
    page.get_by_label("Workflow").select_option("agent")
    calls = project.folder / "calls.txt"
    before = len(calls.read_text()) if calls.exists() else 0
    page.get_by_role("button", name="Run", exact=True).click()
    expect(page.get_by_role("dialog")).to_contain_text("up to 350 requests")
    page.get_by_role("button", name="Cancel").click()
    expect(page.locator("#title")).not_to_contain_text("running")
    assert (len(calls.read_text()) if calls.exists() else 0) == before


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
