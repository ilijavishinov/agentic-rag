"""Finding passages. Every retriever answers the same `search(query)` call."""

from agentic_rag.retrieval.base import Retriever, SearchQuery
from agentic_rag.retrieval.copies import without_copies
from agentic_rag.retrieval.corpus import Corpus
from agentic_rag.retrieval.embeddings import DspyEmbedder, Embedder, HashingEmbedder
from agentic_rag.retrieval.fusion import ReciprocalRankFusion
from agentic_rag.retrieval.hybrid import HybridRetriever, WeightedRetriever
from agentic_rag.retrieval.keyword import KeywordRetriever
from agentic_rag.retrieval.relaxation import RelaxingRetriever
from agentic_rag.retrieval.store import KnowledgeStore
from agentic_rag.retrieval.vector import VectorRetriever

__all__ = [
    "Corpus",
    "DspyEmbedder",
    "Embedder",
    "HashingEmbedder",
    "HybridRetriever",
    "KeywordRetriever",
    "KnowledgeStore",
    "ReciprocalRankFusion",
    "RelaxingRetriever",
    "Retriever",
    "SearchQuery",
    "VectorRetriever",
    "WeightedRetriever",
    "without_copies",
]
