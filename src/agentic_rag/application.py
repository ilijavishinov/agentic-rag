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
from agentic_rag.ingestion import (
    DeletionGuard,
    GraphBuilder,
    HeadingChunker,
    IngestionPipeline,
    MarkdownFolder,
)
from agentic_rag.llm import Effort, LanguageModels
from agentic_rag.retrieval import (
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
    GraphIndex,
    GraphUnavailableError,
    Neo4jGraph,
    Neo4jSettings,
)
from agentic_rag.settings import GraphName, RerankerName, Settings
from agentic_rag.steps import (
    CheckEvidence,
    CrossEncoderReranker,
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
    def retriever(self) -> Retriever:
        chunks, vectors = self.store.load()
        if not chunks:
            raise EmptyIndexError("The index is empty. Run `rag ingest` first.")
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
                    WeightedRetriever(self.graph, self.settings.graph_weight),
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

    def ingestion(self) -> IngestionPipeline:
        return IngestionPipeline(
            source=MarkdownFolder(self.settings.documents),
            chunker=HeadingChunker(self.settings.chunk_tokens),
            embedder=self._embedder,
            store=self.store,
            guard=DeletionGuard(self.settings.max_deleted_share),
        )

    def search(self, *, strict: bool = False) -> Search:
        """The complete search, as every workflow uses it. See `Search` for `strict`."""
        extra = self.settings.graph_extra_results if self.graph is not None else 0
        return Search(
            self.retriever,
            self._reranker(),
            limit=self.settings.results_per_search + extra,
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
        return Assistant(self.workflow(name, prompts))

    def _standard(self) -> Workflow:
        return StandardWorkflow(ParseQuestion(), self.search(), WriteAnswer())

    def _two_pass(self) -> Workflow:
        return TwoPassWorkflow(ParseQuestion(), self.search(), PickDocuments(), WriteAnswer())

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
            self.store.titles(),
            max_hops=self.settings.max_hops,
        )

    def _agent(self) -> Workflow:
        return AgentWorkflow(
            ParseQuestion(),
            self.search(),
            WriteAnswer(),
            self.store.titles(),
            max_turns=self.settings.max_agent_turns,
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
