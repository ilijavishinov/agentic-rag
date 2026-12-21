"""The `rag` command."""

from __future__ import annotations

import asyncio
import json
import logging
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer
import uvicorn

from agentic_rag.application import Application, EmptyIndexError, WorkflowName
from agentic_rag.assistant import Assistant, Finished, Progress, Token
from agentic_rag.domain import Answer, Turn
from agentic_rag.evaluation import (
    Evaluator,
    JudgeMetric,
    Kind,
    default_metric,
    evaluate_search,
    load_cases,
    split_cases,
)
from agentic_rag.ingestion import IngestionReport, MassDeletionError
from agentic_rag.llm import Effort
from agentic_rag.optimization import GepaOptimizer
from agentic_rag.retrieval import SearchQuery
from agentic_rag.retrieval.graph import GraphUnavailableError
from agentic_rag.settings import GraphName, RerankerName, Settings
from agentic_rag.steps import RerankerUnavailableError, Search, StepSettings
from agentic_rag.web import create_web_app

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)


class Part(StrEnum):
    TRAIN = "train"
    VALIDATION = "validation"
    HOLDOUT = "holdout"
    ALL = "all"


WorkflowOption = Annotated[
    WorkflowName, typer.Option("--workflow", "-w", help="How to answer the question.")
]
PromptsOption = Annotated[
    Path | None, typer.Option("--prompts", "-p", help="Use optimized prompts from this file.")
]
RerankOption = Annotated[
    RerankerName | None,
    typer.Option(
        help="Let this reranker reorder the search results. "
        "`cross-encoder` needs `uv sync --extra cross-encoder`."
    ),
]
GraphOption = Annotated[
    GraphName | None,
    typer.Option("--graph", "-g", help="Search this graph too. Needs `rag build-graph` once."),
]


@app.command()
def ingest(
    allow_mass_deletion: Annotated[
        bool, typer.Option(help="Continue even if many documents would be deleted.")
    ] = False,
) -> None:
    """Bring the index up to date with the documents."""
    try:
        report = Application().ingestion().run(allow_mass_deletion=allow_mass_deletion)
    except MassDeletionError as error:
        raise _stop(error) from error
    typer.echo(_summary(report))


@app.command()
def build_graph(
    graph: Annotated[GraphName, typer.Option("--graph", "-g")] = GraphName.NEO4J,
    allow_mass_deletion: Annotated[
        bool, typer.Option(help="Continue even if many documents would be deleted.")
    ] = False,
) -> None:
    """Bring the graph up to date with the index. Calls a model for every changed document."""
    application = Application(Settings(graph=graph))
    application.connect()
    try:
        report = application.graph_builder().run(
            allow_mass_deletion=allow_mass_deletion,
            on_document=lambda document_id: typer.secho(f"  {document_id}", dim=True),
        )
    except (MassDeletionError, GraphUnavailableError) as error:
        raise _stop(error) from error
    typer.echo(_summary(report))
    typer.secho(application.models.ledger.summary(), dim=True)


@app.command()
def search(query: str, limit: int = 5, graph: GraphOption = None) -> None:
    """Search without a model, to see what the retriever finds."""
    application = Application(Settings(graph=graph))
    for hit in _open_search(application)(query=SearchQuery(query, limit=limit)):
        typer.secho(f"{hit.score:.4f}  {hit.chunk.source}  ({hit.chunk.id})", bold=True)
        typer.echo(f"{hit.chunk.text}\n")


@app.command()
def ask(
    question: str,
    workflow: WorkflowOption = WorkflowName.MULTI_HOP,
    prompts: PromptsOption = None,
    rerank: RerankOption = None,
    graph: GraphOption = None,
) -> None:
    """Answer one question and show every step."""
    application = _connect(rerank, graph)
    asyncio.run(_show(application.assistant(workflow, prompts), question, []))
    typer.secho(application.models.ledger.summary(), dim=True)


@app.command()
def chat(
    workflow: WorkflowOption = WorkflowName.MULTI_HOP,
    prompts: PromptsOption = None,
    rerank: RerankOption = None,
    graph: GraphOption = None,
) -> None:
    """Have a conversation. Follow-up questions work. An empty line ends it."""
    assistant = _connect(rerank, graph).assistant(workflow, prompts)
    history: list[Turn] = []
    while question := typer.prompt("\nYou", default="", show_default=False).strip():
        answer = asyncio.run(_show(assistant, question, history))
        history.append(Turn(question, answer.text))


@app.command()
def serve(port: int = 8000, rerank: RerankOption = None, graph: GraphOption = None) -> None:
    """Serve a web page for asking questions, on http://localhost:8000 by default."""
    application = _connect(rerank, graph)
    assistants = {name.value: application.assistant(name) for name in WorkflowName}
    web = create_web_app(assistants, default=WorkflowName.MULTI_HOP)
    # Only this computer can connect. Every question uses the owner's Claude plan.
    uvicorn.run(web, host="127.0.0.1", port=port, access_log=False)


@app.command()
def evaluate_retrieval(
    limit: int = 4, rerank: RerankOption = None, graph: GraphOption = None
) -> None:
    """Score the search alone on all questions. Only `--rerank claude` uses your Claude plan."""
    application = _connect(rerank, graph)
    cases = load_cases(application.settings.questions)
    search = application.search(strict=True)
    try:
        reports = evaluate_search(lambda query: search(query=query), cases, limit=limit)
    except RerankerUnavailableError as error:
        raise _stop(error) from error
    typer.echo(f"{'kind':<14}{'recall':>8}{'MRR':>8}   ({limit} results per question)")
    for kind, report in reports.items():
        typer.echo(f"{kind:<14}{report.recall:>8.2f}{report.reciprocal_rank:>8.2f}")
    if rerank == RerankerName.CLAUDE:
        typer.secho(application.models.ledger.summary(), dim=True)


@app.command()
def evaluate(
    workflow: WorkflowOption = WorkflowName.STANDARD,
    prompts: PromptsOption = None,
    part: Annotated[
        Part, typer.Option(help="Which questions. `all` is only fair for default prompts.")
    ] = Part.HOLDOUT,
    kind: Annotated[Kind | None, typer.Option(help="Only this kind of question.")] = None,
    judge: Annotated[bool, typer.Option(help="Also let the model grade each answer.")] = False,
    rerank: RerankOption = None,
    graph: GraphOption = None,
) -> None:
    """Answer a group of questions and score the answers."""
    application = _connect(rerank, graph)
    everything = load_cases(application.settings.questions)
    group = everything if part == Part.ALL else getattr(split_cases(everything), part)
    cases = [case for case in group if kind in (None, case.kind)]
    if not cases:
        raise typer.BadParameter(f"There are no {kind} questions in the {part} group")
    grader = JudgeMetric(StepSettings(lm=application.models.at(Effort.MEDIUM))) if judge else None
    report = Evaluator(cases, default_metric(grader)).run(application.workflow(workflow, prompts))

    for row in report.rows:
        color = "green" if row.score > 0.99 else "yellow" if row.score > 0.5 else "red"
        typer.secho(f"{row.score:.2f}  {row.case.question}", fg=color)
        typer.echo(f"      {row.answer}")
        if row.score <= 0.99:
            typer.secho(f"      {row.feedback}", dim=True)
    typer.echo(f"\n{'kind':<14}{'n':>4}{'answer':>9}{'sources':>9}")
    for name, (count, score, recall) in report.by_kind().items():
        shown = f"{recall:.2f}" if recall is not None else "-"
        typer.echo(f"{name:<14}{count:>4}{score:>9.2f}{shown:>9}")
    typer.secho(
        f"\n{workflow}: {report.score:.2f} on {len(cases)} questions, "
        f"{report.calls_per_question:.1f} model calls per question",
        bold=True,
    )
    typer.secho(application.models.ledger.summary(), dim=True)


@app.command()
def optimize(
    workflow: WorkflowOption = WorkflowName.STANDARD,
    step: Annotated[
        list[str] | None, typer.Option(help="Change just this step. Repeatable.")
    ] = None,
    budget: Annotated[
        int, typer.Option(help="How often a question may be answered and scored.")
    ] = 40,
) -> None:
    """Improve the prompts of a workflow with GEPA and save them as JSON.

    This sends many requests and uses up your Claude plan. Start with a small budget.
    """
    application = _connect(log_level=logging.INFO)
    split = split_cases(load_cases(application.settings.questions))
    optimizer = GepaOptimizer(
        default_metric(),
        reflection_model=application.models.at(Effort.HIGH),
        steps=step or [],
        max_runs=budget,
    )
    improved = optimizer.optimize(application.workflow(workflow), split.train, split.validation)
    target = application.settings.prompts / f"{workflow}-gepa.json"
    target.parent.mkdir(exist_ok=True)
    improved.save(target)
    typer.secho(f"Saved {target}", bold=True)
    typer.echo(f"Compare with: rag evaluate -w {workflow} -p {target}")
    typer.secho(application.models.ledger.summary(), dim=True)


@app.command()
def prompts(
    workflow: WorkflowOption = WorkflowName.STANDARD,
    file: Annotated[Path | None, typer.Argument(help="A file that `optimize` wrote.")] = None,
) -> None:
    """Show the instruction of each step, or what an optimizer changed."""
    default = dict(Application().workflow(workflow).named_predictors())
    saved = json.loads(file.read_text()) if file else {}
    for name, predictor in default.items():
        instruction = predictor.signature.instructions
        state = saved.get(name, {})
        new = state.get("signature", {}).get("instructions", instruction)
        typer.secho(f"\n{name}", bold=True)
        if new == instruction:
            typer.echo(instruction)
        else:
            typer.secho(f"- {instruction}", fg="red")
            typer.secho(f"+ {new}", fg="green")


def _connect(
    rerank: RerankerName | None = None,
    graph: GraphName | None = None,
    log_level: int = logging.WARNING,
) -> Application:
    logging.getLogger("dspy").setLevel(log_level)
    application = Application(Settings(rerank=rerank, graph=graph))
    application.connect()
    _open_search(application)
    return application


def _open_search(application: Application) -> Search:
    """Opens the search now, so that a missing index, server or package is reported first."""
    try:
        search = application.search()
        if application.graph is not None:
            pending = application.graph_builder().pending()
            if changes := len(pending.added) + len(pending.updated) + len(pending.deleted):
                command = f"rag build-graph -g {application.settings.graph}"
                message = f"The graph is out of date for {changes} documents. Run `{command}`."
                typer.secho(message, fg="yellow", err=True)
        return search
    except (EmptyIndexError, GraphUnavailableError, RerankerUnavailableError) as error:
        raise _stop(error) from error


def _stop(error: Exception) -> typer.Exit:
    """Show an error that the user can fix, without a traceback."""
    typer.secho(str(error), fg="red", err=True)
    return typer.Exit(1)


def _summary(report: IngestionReport) -> str:
    return (
        f"{len(report.added)} added, {len(report.updated)} updated, "
        f"{len(report.deleted)} deleted, {report.unchanged} unchanged"
    )


async def _show(assistant: Assistant, question: str, history: list[Turn]) -> Answer:
    """Print progress and tokens as they arrive, then the checked sources."""
    streamed = False
    answer: Answer | None = None
    async for event in assistant.stream(question, history):
        match event:
            case Progress(message):
                typer.secho(f"  {message}", dim=True)
            case Token(text):
                if not streamed:
                    typer.echo()
                streamed = True
                typer.echo(text, nl=False)
            case Finished(result):
                answer = result
    assert answer is not None
    typer.echo("" if streamed else f"\n{answer.text}")
    if answer.rejected_markers:
        typer.secho(f"\n  Removed invalid markers: {list(answer.rejected_markers)}", fg="yellow")
        if streamed:  # What is already on the screen cannot be changed, so show it again.
            typer.echo(f"\nCorrected answer: {answer.text}")
    typer.echo()
    for citation in answer.citations:
        typer.echo(f"  [{citation.marker}] {citation.source}")
    return answer
