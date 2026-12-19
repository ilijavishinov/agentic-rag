from agentic_rag.domain import Chunk, SearchHit
from agentic_rag.steps import Evidence, resolve_citations


def test_a_chunk_keeps_its_number(chunks: list[Chunk]) -> None:
    hits = [SearchHit(chunk, 1.0) for chunk in chunks]
    evidence = Evidence()
    assert evidence.add("first", hits[:2]) == [1, 2]
    assert evidence.add("second", [hits[2], hits[0]]) == [3, 1]
    assert evidence.searches == ("first", "second")
    assert evidence.render([3]) == "[3] People\nThe harbour master is Mara Lind."
    assert evidence.render().count("north bridge") == 1


def test_empty_evidence_is_stated_in_the_prompt() -> None:
    assert Evidence().render() == "(no passages found)"


def test_invalid_citations_are_removed(chunks: list[Chunk]) -> None:
    text, citations, rejected = resolve_citations(
        "It is closed by the harbour master [1, 9]. She is Mara Lind [3][12].", tuple(chunks)
    )
    assert text == "It is closed by the harbour master [1]. She is Mara Lind [3]."
    assert [(c.marker, c.document_id) for c in citations] == [(1, "bridges"), (3, "people")]
    assert rejected == (9, 12)


def test_text_without_markers_is_unchanged() -> None:
    assert resolve_citations("No sources.", ()) == ("No sources.", (), ())
