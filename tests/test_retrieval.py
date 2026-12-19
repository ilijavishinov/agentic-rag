import copy

from agentic_rag.domain import Chunk, SearchHit
from agentic_rag.retrieval import (
    HashingEmbedder,
    HybridRetriever,
    KeywordRetriever,
    ReciprocalRankFusion,
    RelaxingRetriever,
    Retriever,
    SearchQuery,
    VectorRetriever,
    WeightedRetriever,
)
from conftest import make_chunk


class FixedRetriever(Retriever):
    """Returns the same chunks for every query, best first."""

    def __init__(self, *chunks: Chunk) -> None:
        self._hits = [SearchHit(chunk, 1 / rank) for rank, chunk in enumerate(chunks, 1)]

    def search(self, query: SearchQuery) -> list[SearchHit]:
        return self._hits[: query.limit]


def ids(hits: list[SearchHit]) -> list[str]:
    return [hit.chunk.id for hit in hits]


def test_keyword_search_prefers_rare_words(retriever: KeywordRetriever) -> None:
    assert ids(retriever.search(SearchQuery("Is the bridge blue?")))[0] == "bridges#1"
    assert retriever.search(SearchQuery("zebra")) == []


def test_vector_search_matches_other_word_forms(
    chunks: list[Chunk], retriever: KeywordRetriever
) -> None:
    embedder = HashingEmbedder()
    vectors = embedder.embed([chunk.searchable_text for chunk in chunks])
    query = SearchQuery("painting", limit=1)
    assert retriever.search(query) == []
    assert ids(VectorRetriever(chunks, vectors, embedder).search(query)) == ["bridges#1"]


def test_fusion_rewards_agreement_and_respects_weights() -> None:
    a, b, c = (SearchHit(make_chunk(name, name), 1.0) for name in "abc")
    fusion = ReciprocalRankFusion()
    assert ids(fusion.fuse([(1, [a, b]), (1, [b, c])]))[0] == "b#0"
    assert ids(fusion.fuse([(3, [a]), (1, [c])])) == ["a#0", "c#0"]


def test_hybrid_search_looks_deeper_than_the_limit() -> None:
    a, b, c = (make_chunk(name, name) for name in "abc")
    hybrid = HybridRetriever(
        [WeightedRetriever(FixedRetriever(a, c)), WeightedRetriever(FixedRetriever(b, c))]
    )
    # `c` is never first, but it is the only chunk that both parts return.
    assert ids(hybrid.search(SearchQuery("anything", limit=1))) == ["c#0"]


def test_filters(retriever: KeywordRetriever) -> None:
    only_people = SearchQuery("harbour master", document_ids=frozenset({"people"}))
    assert ids(retriever.search(only_people)) == ["people#0"]
    with_name = SearchQuery("harbour master", required_terms=("Mara",))
    assert ids(retriever.search(with_name)) == ["people#0"]


def test_relaxing_drops_required_terms_but_not_the_document_filter(
    retriever: KeywordRetriever,
) -> None:
    relaxing = RelaxingRetriever(retriever)
    strict = SearchQuery(
        "harbour master",
        required_terms=("captain", "admiral"),
        document_ids=frozenset({"people"}),
    )
    assert retriever.search(strict) == []
    assert ids(relaxing.search(strict)) == ["people#0"]

    one_matches = SearchQuery("harbour master", required_terms=("Mara", "captain"))
    assert ids(relaxing.search(one_matches)) == ["people#0"]


def test_copies_share_the_index(retriever: KeywordRetriever) -> None:
    assert copy.deepcopy(retriever) is retriever
