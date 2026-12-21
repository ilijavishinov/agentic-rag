"""The composition root: the only place that knows which parts are used together.

Every other class receives what it needs through its constructor. To swap a part, change it
here or subclass `Application`.
"""

from __future__ import annotations

from collections.abc import Callable
from enum import StrEnum
from functools import cached_property
from pathlib import Path

import dspy
from dspy.lm15 import Message, Request

from agentic_rag.assistant import Assistant
from agentic_rag.evaluation import (
    EvaluationService,
    EvaluationStore,
    JudgeMetric,
    Metric,
    default_metric,
    load_cases,
)
from agentic_rag.ingestion import (
    DeletionGuard,
    GraphBuilder,
    HeadingChunker,
    IngestionPipeline,
    MarkdownFolder,
)
from agentic_rag.llm import Effort, LanguageModels
from agentic_rag.retrieval import (
    Corpus,
    Embedder,
    HashingEmbedder,
    HybridRetriever,
    KeywordRetriever,
    KnowledgeStore,
    ReciprocalRankFusion,
    RelaxingRetriever,
    Retriever,
    VectorRetriever,
    WeightedRetriever,
)
from agentic_rag.retrieval.graph import (
    CurrentGraph,
    GraphIndex,
    GraphUnavailableError,
    Neo4jGraph,
    Neo4jSettings,
)
from agentic_rag.settings import GraphName, RerankerName, Settings
from agentic_rag.steps import (
    CheckEvidence,
    CrossEncoderReranker,
    DescribeChunks,
    ExtractFacts,
    ParseQuestion,
    PickDocuments,
    PlanSearches,
    Reranker,
    RerankPassages,
    Search,
    StepSettings,
    WriteAnswer,
)
from agentic_rag.tracing import TraceStore
from agentic_rag.workflows import (
    AgentWorkflow,
    MultiHopWorkflow,
    StandardWorkflow,
    TwoPassWorkflow,
    Workflow,
)


class WorkflowName(StrEnum):
    STANDARD = "standard"
    TWO_PASS = "two-pass"
    MULTI_HOP = "multi-hop"
    AGENT = "agent"


class EmptyIndexError(RuntimeError):
    """Raised when a search is needed before anything was ingested."""


class EmbedderChangedError(RuntimeError):
    """Raised when the index was made with another embedder than the one in use.

    Vectors of two embedders cannot be compared. The search would not fail, it would quietly
    return the wrong passages.
    """


class Application:
    def __init__(
        self,
        settings: Settings | None = None,
        *,
        models: LanguageModels | None = None,
        embedder: Embedder | None = None,
        graph: GraphIndex | None = None,
    ) -> None:
        """`graph` is used in place of the one that `settings.graph` names."""
        self.settings = settings or Settings()
        self.models = models or LanguageModels(self.settings.model)
        self._embedder = embedder or HashingEmbedder()
        self._given_graph = graph

    def connect(self) -> None:
        """Make Sonnet at low effort the default model of DSPy in this process.

        Steps that need something else carry their own `StepSettings`.
        """
        dspy.configure(lm=self.models.at(Effort.LOW))

    @cached_property
    def store(self) -> KnowledgeStore:
        return KnowledgeStore(self.settings.index)

    @cached_property
    def corpus(self) -> Corpus:
        return Corpus(self.store.load()[0])

    @cached_property
    def traces(self) -> TraceStore:
        return TraceStore(self.settings.traces)

    @cached_property
    def retriever(self) -> Retriever:
        chunks, vectors = self.store.load()
        if not chunks:
            raise EmptyIndexError("The index is empty. Run `rag ingest` first.")
        if others := self.store.embeddings() - {self._embedder.version}:
            raise EmbedderChangedError(
                f"The index was made with the embedder {', '.join(sorted(others))}, but "
                f"{self._embedder.version} is in use. Run `rag ingest` to embed everything again."
            )
        hybrid = HybridRetriever(
            [
                WeightedRetriever(KeywordRetriever(chunks), self.settings.keyword_weight),
                WeightedRetriever(
                    VectorRetriever(chunks, vectors, self._embedder), self.settings.vector_weight
                ),
            ]
        )
        if self.graph is not None:
            if not self.graph.fingerprints():
                name = self.settings.graph or "..."
                raise EmptyIndexError(f"The graph is empty. Run `rag build-graph -g {name}` first.")
            # Keywords and vectors both look for similar words, so they mostly agree. As two votes
            # they would push out the passages that only the graph finds, and those are the point
            # of it. A small `k` makes the first places of each list count much more.
            hybrid = HybridRetriever(
                [
                    WeightedRetriever(hybrid, 1.0),
                    WeightedRetriever(
                        CurrentGraph(self.graph, self.corpus), self.settings.graph_weight
                    ),
                ],
                ReciprocalRankFusion(k=2),
            )
        return RelaxingRetriever(hybrid)

    @cached_property
    def graph(self) -> GraphIndex | None:
        """The GraphRAG that takes part in the search, if there is one."""
        if self._given_graph is not None:
            return self._given_graph
        match self.settings.graph:
            case None:
                return None
            case GraphName.NEO4J:
                # Built once and used for every question, so the extraction gets more effort.
                extract = ExtractFacts(
                    StepSettings(lm=self.models.at(Effort.MEDIUM), adapter=dspy.JSONAdapter())
                )
                return Neo4jGraph(Neo4jSettings.from_environment(), extract)
            case GraphName.LIGHTRAG:
                return self._lightrag()

    def _lightrag(self) -> GraphIndex:
        try:
            from agentic_rag.retrieval.graph.lightrag import LightRagGraph
        except ModuleNotFoundError as error:
            advice = "LightRAG is not installed. Run `uv sync --extra lightrag` first."
            raise GraphUnavailableError(advice) from error
        model = self.models.at(Effort.MEDIUM)

        def complete(system: str, prompt: str) -> str:
            request = Request(model.model, (Message.user(prompt),), system=system or None)
            return str(model(request).text)

        return LightRagGraph(self.settings.lightrag, complete, model.model, self._embedder)

    def graph_builder(self) -> GraphBuilder:
        if self.graph is None:
            raise ValueError("No graph was chosen")
        guard = DeletionGuard(self.settings.max_deleted_share)
        return GraphBuilder(self.store, self.graph, guard)

    def ingestion(self, *, summaries: bool | None = None) -> IngestionPipeline:
        """`summaries` adds a line by a model to each chunk, at one call per changed document.

        The index remembers the choice. Otherwise, the next plain `rag ingest` would see other
        chunks than before and throw the paid lines away.
        """
        if summaries is not None:
            self.store.choose("summaries", "yes" if summaries else "no")
        describe = None
        if self.store.choice("summaries") == "yes":
            settings = StepSettings(lm=self.models.at(Effort.LOW), adapter=dspy.JSONAdapter())
            describe = DescribeChunks(settings)
        return IngestionPipeline(
            source=MarkdownFolder(self.settings.documents),
            chunker=HeadingChunker(self.settings.chunk_tokens),
            embedder=self._embedder,
            store=self.store,
            guard=DeletionGuard(self.settings.max_deleted_share),
            describe=describe,
        )

    def search(self, *, strict: bool = False) -> Search:
        """The complete search, as every workflow uses it. See `Search` for `strict`."""
        extra = self.settings.graph_extra_results if self.graph is not None else 0
        return Search(
            self.retriever,
            self._reranker(),
            corpus=self.corpus,
            limit=self.settings.results_per_search + extra,
            candidates=self.settings.search_candidates,
            strict=strict,
        )

    def workflow(self, name: WorkflowName, prompts: Path | None = None) -> Workflow:
        """Build a workflow, optionally with optimized prompts from a JSON file."""
        builders: dict[WorkflowName, Callable[[], Workflow]] = {
            WorkflowName.STANDARD: self._standard,
            WorkflowName.TWO_PASS: self._two_pass,
            WorkflowName.MULTI_HOP: self._multi_hop,
            WorkflowName.AGENT: self._agent,
        }
        workflow = builders[name]()
        if prompts is not None:
            workflow.load(prompts)
        return workflow

    def assistant(self, name: WorkflowName, prompts: Path | None = None) -> Assistant:
        return Assistant(self.workflow(name, prompts), self.traces, name=name.value)

    @property
    def search_setup(self) -> str:
        """The choices that change a score, in words, to tell reports apart."""
        settings = self.settings
        parts = [f"{settings.results_per_search} results per search"]
        parts += [f"{settings.graph} graph"] if settings.graph else []
        parts += [f"{settings.rerank} reranker"] if settings.rerank else []
        parts += ["with summaries"] if self.store.choice("summaries") == "yes" else []
        return ", ".join(parts)

    @cached_property
    def evaluations(self) -> EvaluationStore:
        return EvaluationStore(self.settings.evaluations)

    def metric(self, judge: bool = False) -> Metric:
        """How answers are scored, optionally with Claude as a judge."""
        model = StepSettings(lm=self.models.at(Effort.MEDIUM)) if judge else None
        return default_metric(JudgeMetric(model) if model else None)

    def evaluation(self) -> EvaluationService:
        # Scoring the search must stay free, because the page does it without asking.
        free = self.settings.rerank != RerankerName.CLAUDE
        search = self.search(strict=True)
        return EvaluationService(
            load_cases(self.settings.questions),
            {name.value: self.workflow(name) for name in WorkflowName},
            self.metric,
            self.evaluations,
            search=(lambda query: search(query=query)) if free else None,
            text_of=self.corpus.text_of,
            setup=self.search_setup,
        )

    def _standard(self) -> Workflow:
        return StandardWorkflow(
            ParseQuestion(),
            self.search(),
            WriteAnswer(),
            context_tokens=self.settings.context_tokens,
        )

    def _two_pass(self) -> Workflow:
        return TwoPassWorkflow(
            ParseQuestion(),
            self.search(),
            PickDocuments(),
            WriteAnswer(),
            first_pass_limit=self.settings.search_candidates,
            context_tokens=self.settings.context_tokens,
        )

    def _multi_hop(self) -> Workflow:
        # Planning returns nested objects, which JSON expresses best. Planning and checking
        # decide how the run continues, so they get more effort than the other steps.
        careful = self.models.at(Effort.MEDIUM)
        return MultiHopWorkflow(
            ParseQuestion(),
            PlanSearches(StepSettings(lm=careful, adapter=dspy.JSONAdapter())),
            self.search(),
            CheckEvidence(StepSettings(lm=careful)),
            WriteAnswer(),
            self.corpus.titles,
            max_hops=self.settings.max_hops,
            context_tokens=self.settings.context_tokens,
        )

    def _agent(self) -> Workflow:
        return AgentWorkflow(
            ParseQuestion(),
            self.search(),
            WriteAnswer(),
            self.corpus.titles,
            max_turns=self.settings.max_agent_turns,
            context_tokens=self.settings.context_tokens,
        )

    def _reranker(self) -> Reranker | None:
        match self.settings.rerank:
            case None:
                return None
            case RerankerName.CLAUDE:
                return RerankPassages()
            case RerankerName.CROSS_ENCODER:
                return self._cross_encoder

    @cached_property
    def _cross_encoder(self) -> Reranker:
        """One for all workflows, so that the model is in memory only once."""
        return CrossEncoderReranker.from_fastembed(
            self.settings.cross_encoder, self.settings.local_models
        )
