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

from agentic_rag.assistant import Assistant
from agentic_rag.ingestion import (
    DeletionGuard,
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
    RelaxingRetriever,
    Retriever,
    VectorRetriever,
    WeightedRetriever,
)
from agentic_rag.settings import Settings
from agentic_rag.steps import (
    CheckEvidence,
    ParseQuestion,
    PickDocuments,
    PlanSearches,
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


class Application:
    def __init__(
        self,
        settings: Settings | None = None,
        *,
        models: LanguageModels | None = None,
        embedder: Embedder | None = None,
    ) -> None:
        self.settings = settings or Settings()
        self.models = models or LanguageModels(self.settings.model)
        self._embedder = embedder or HashingEmbedder()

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
            raise RuntimeError("The index is empty. Run `rag ingest` first.")
        hybrid = HybridRetriever(
            [
                WeightedRetriever(KeywordRetriever(chunks), self.settings.keyword_weight),
                WeightedRetriever(
                    VectorRetriever(chunks, vectors, self._embedder), self.settings.vector_weight
                ),
            ]
        )
        return RelaxingRetriever(hybrid)

    def ingestion(self) -> IngestionPipeline:
        return IngestionPipeline(
            source=MarkdownFolder(self.settings.documents),
            chunker=HeadingChunker(self.settings.chunk_tokens),
            embedder=self._embedder,
            store=self.store,
            guard=DeletionGuard(self.settings.max_deleted_share),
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
        return StandardWorkflow(ParseQuestion(), self._search(), WriteAnswer())

    def _two_pass(self) -> Workflow:
        return TwoPassWorkflow(ParseQuestion(), self._search(), PickDocuments(), WriteAnswer())

    def _multi_hop(self) -> Workflow:
        # Planning returns nested objects, which JSON expresses best. Planning and checking
        # decide how the run continues, so they get more effort than the other steps.
        careful = self.models.at(Effort.MEDIUM)
        return MultiHopWorkflow(
            ParseQuestion(),
            PlanSearches(StepSettings(lm=careful, adapter=dspy.JSONAdapter())),
            self._search(),
            CheckEvidence(StepSettings(lm=careful)),
            WriteAnswer(),
            self.store.titles(),
            max_hops=self.settings.max_hops,
        )

    def _agent(self) -> Workflow:
        return AgentWorkflow(
            ParseQuestion(),
            self._search(),
            WriteAnswer(),
            self.store.titles(),
            max_turns=self.settings.max_agent_turns,
        )

    def _search(self) -> Search:
        reranker = RerankPassages() if self.settings.rerank else None
        return Search(self.retriever, reranker, limit=self.settings.results_per_search)
