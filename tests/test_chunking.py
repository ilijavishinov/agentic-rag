from agentic_rag.domain import Document
from agentic_rag.ingestion import HeadingChunker


def split(text: str, max_tokens: int = 200) -> list[tuple[str, str]]:
    chunks = HeadingChunker(max_tokens).split(Document("doc", "Doc", text))
    return [(chunk.section, chunk.text) for chunk in chunks]


def test_each_section_becomes_a_chunk_with_its_heading_path() -> None:
    text = "# Doc\n\nIntro.\n\n## A\n\nOne.\n\n### A1\n\nTwo.\n\n## B\n\nThree."
    assert split(text) == [("", "Intro."), ("A", "One."), ("A > A1", "Two."), ("B", "Three.")]


def test_long_sections_are_split_between_sentences() -> None:
    sentences = [f"Sentence number {n} has a few words." for n in range(12)]
    pieces = [text for _, text in split("## A\n\n" + " ".join(sentences), max_tokens=30)]
    assert len(pieces) > 1
    assert all(len(piece) // 4 <= 30 for piece in pieces)
    assert " ".join(" ".join(pieces).split()) == " ".join(sentences)


def test_a_table_is_never_split() -> None:
    table = "| a | b |\n|---|---|\n" + "\n".join(f"| row {n} | value. Next |" for n in range(30))
    pieces = [text for _, text in split(f"## A\n\nBefore.\n\n{table}\n\nAfter.", max_tokens=20)]
    assert table in pieces


def test_ids_are_unique_and_text_is_indexed_with_its_headings() -> None:
    chunks = HeadingChunker().split(Document("doc", "Doc", "# Doc\n\n## A\n\nOne.\n\n## B\n\nTwo."))
    assert [chunk.id for chunk in chunks] == ["doc#0", "doc#1"]
    assert chunks[0].searchable_text == "Doc > A\nOne."
