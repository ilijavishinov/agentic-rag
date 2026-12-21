import re

from agentic_rag.domain import Chunk, SearchHit
from agentic_rag.steps import Evidence, resolve_citations
from agentic_rag.steps.passages import NOTE


def test_a_chunk_keeps_its_number(chunks: list[Chunk]) -> None:
    hits = [SearchHit(chunk, 1.0) for chunk in chunks]
    evidence = Evidence()
    assert evidence.add("first", hits[:2]) == [1, 2]
    assert evidence.add("second", [hits[2], hits[0]]) == [3, 1]
    assert evidence.searches == ("first", "second")
    assert evidence.render([3]) == f"{NOTE}\n\n[3] People\nThe harbour master is Mara Lind."
    assert evidence.render().count("north bridge") == 1


def test_empty_evidence_is_stated_in_the_prompt() -> None:
    assert Evidence().render() == "(no passages found)"


def _numbers(text: str) -> list[int]:
    return [int(number) for number in re.findall(r"^\[(\d+)\]", text, re.MULTILINE)]


def test_the_strongest_passages_come_first(chunks: list[Chunk]) -> None:
    evidence = Evidence()
    evidence.add("first", [SearchHit(chunk, 1.0) for chunk in chunks[:3]])
    evidence.add("second", [SearchHit(chunks[2], 0.1), SearchHit(chunks[3], 0.1)])
    # Passage 3 was found by both searches. Its number does not change, only its place.
    assert _numbers(evidence.render()) == [3, 1, 2, 4]


def test_what_does_not_fit_is_left_out_but_can_still_be_cited(chunks: list[Chunk]) -> None:
    evidence = Evidence(max_tokens=25)
    evidence.add("first", [SearchHit(chunk, 1.0) for chunk in chunks])
    choice = evidence.select()
    assert (choice.sent, choice.left_out) == ((1, 2), (3, 4))
    assert _numbers(evidence.for_answer()) == [1, 2]
    assert len(evidence.chunks) == 4
    # A single passage above the limit is better than an empty prompt.
    assert Evidence(max_tokens=1).select().sent == ()
    tiny = Evidence(max_tokens=1)
    tiny.add("first", [SearchHit(chunks[0], 1.0)])
    assert tiny.select().sent == (1,)


def test_invalid_citations_are_removed(chunks: list[Chunk]) -> None:
    text, citations, rejected = resolve_citations(
        "It is closed by the harbour master [1, 9]. She is Mara Lind [3][12].", tuple(chunks)
    )
    assert text == "It is closed by the harbour master [1]. She is Mara Lind [3]."
    assert [(c.marker, c.document_id) for c in citations] == [(1, "bridges"), (3, "people")]
    assert rejected == (9, 12)


def test_text_without_markers_is_unchanged() -> None:
    assert resolve_citations("No sources.", ()) == ("No sources.", (), ())
