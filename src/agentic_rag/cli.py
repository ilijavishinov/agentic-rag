"""The `rag` command."""

from __future__ import annotations

import asyncio
import json
import logging
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer

from agentic_rag.application import Application, WorkflowName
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
from agentic_rag.ingestion import MassDeletionError
from agentic_rag.llm import Effort
from agentic_rag.optimization import (
    BootstrapOptimizer,
    GepaOptimizer,
    MiproOptimizer,
    PromptOptimizer,
)
from agentic_rag.retrieval import SearchQuery
from agentic_rag.settings import Settings
from agentic_rag.steps import StepSettings

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)


class OptimizerName(StrEnum):
    BOOTSTRAP = "bootstrap"
    MIPRO = "mipro"
    GEPA = "gepa"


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
RerankOption = Annotated[bool, typer.Option(help="Let the model reorder search results.")]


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
        typer.secho(str(error), fg="red", err=True)
        raise typer.Exit(1) from error
    typer.echo(
        f"{len(report.added)} added, {len(report.updated)} updated, "
        f"{len(report.deleted)} deleted, {report.unchanged} unchanged"
    )


@app.command()
def search(query: str, limit: int = 5) -> None:
    """Search without a model, to see what the retriever finds."""
    for hit in Application().retriever.search(SearchQuery(query, limit=limit)):
        typer.secho(f"{hit.score:.4f}  {hit.chunk.source}  ({hit.chunk.id})", bold=True)
        typer.echo(f"{hit.chunk.text}\n")


@app.command()
def ask(
    question: str,
    workflow: WorkflowOption = WorkflowName.MULTI_HOP,
    prompts: PromptsOption = None,
    rerank: RerankOption = False,
) -> None:
    """Answer one question and show every step."""
    application = _connect(rerank)
    asyncio.run(_show(application.assistant(workflow, prompts), question, []))
    typer.secho(application.models.ledger.summary(), dim=True)


@app.command()
def chat(
    workflow: WorkflowOption = WorkflowName.MULTI_HOP,
    prompts: PromptsOption = None,
    rerank: RerankOption = False,
) -> None:
    """Have a conversation. Follow-up questions work. An empty line ends it."""
    assistant = _connect(rerank).assistant(workflow, prompts)
    history: list[Turn] = []
    while question := typer.prompt("\nYou", default="", show_default=False).strip():
        answer = asyncio.run(_show(assistant, question, history))
        history.append(Turn(question, answer.text))


@app.command()
def evaluate_retrieval(limit: int = 4) -> None:
    """Score the search alone on all questions. Free and instant."""
    application = Application()
    cases = load_cases(application.settings.questions)
    typer.echo(f"{'kind':<14}{'recall':>8}{'MRR':>8}   ({limit} results per question)")
    for kind, report in evaluate_search(application.retriever, cases, limit=limit).items():
        typer.echo(f"{kind:<14}{report.recall:>8.2f}{report.reciprocal_rank:>8.2f}")


@app.command()
def evaluate(
    workflow: WorkflowOption = WorkflowName.STANDARD,
    prompts: PromptsOption = None,
    part: Annotated[
        Part, typer.Option(help="Which questions. `all` is only fair for default prompts.")
    ] = Part.HOLDOUT,
    kind: Annotated[Kind | None, typer.Option(help="Only this kind of question.")] = None,
    judge: Annotated[bool, typer.Option(help="Also let the model grade each answer.")] = False,
    rerank: RerankOption = False,
) -> None:
    """Answer a group of questions and score the answers."""
    application = _connect(rerank)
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
    optimizer: Annotated[OptimizerName, typer.Option("--optimizer", "-o")] = OptimizerName.GEPA,
    step: Annotated[
        list[str] | None, typer.Option(help="GEPA only: change just this step. Repeatable.")
    ] = None,
    budget: Annotated[
        int, typer.Option(help="GEPA: question runs. MIPROv2: trials. Bootstrap ignores it.")
    ] = 40,
) -> None:
    """Improve the prompts of a workflow and save them as JSON.

    This sends many requests and uses up your Claude plan. Start with a small budget.
    """
    application = _connect(rerank=False, log_level=logging.INFO)
    split = split_cases(load_cases(application.settings.questions))
    tool = _build_optimizer(application, optimizer, step or [], budget)
    improved = tool.optimize(application.workflow(workflow), split.train, split.validation)
    target = application.settings.prompts / f"{workflow}-{optimizer}.json"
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
        examples = len(state.get("demos", []))
        typer.secho(f"\n{name}" + (f"  (+{examples} examples)" if examples else ""), bold=True)
        if new == instruction:
            typer.echo(instruction)
        else:
            typer.secho(f"- {instruction}", fg="red")
            typer.secho(f"+ {new}", fg="green")


def _connect(rerank: bool, log_level: int = logging.WARNING) -> Application:
    logging.getLogger("dspy").setLevel(log_level)
    application = Application(Settings(rerank=rerank))
    application.connect()
    return application


def _build_optimizer(
    application: Application, name: OptimizerName, steps: list[str], budget: int
) -> PromptOptimizer:
    metric = default_metric()
    match name:
        case OptimizerName.BOOTSTRAP:
            return BootstrapOptimizer(metric)
        case OptimizerName.MIPRO:
            return MiproOptimizer(
                metric,
                task_model=application.models.at(Effort.LOW),
                prompt_model=application.models.at(Effort.HIGH),
                trials=budget,
            )
        case OptimizerName.GEPA:
            return GepaOptimizer(
                metric,
                reflection_model=application.models.at(Effort.HIGH),
                steps=steps,
                max_runs=budget,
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
    typer.echo()
    for citation in answer.citations:
        typer.echo(f"  [{citation.marker}] {citation.source}")
    if answer.rejected_markers:
        typer.secho(f"  Removed invalid markers: {list(answer.rejected_markers)}", fg="yellow")
    return answer
