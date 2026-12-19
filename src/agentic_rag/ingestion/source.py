"""Where documents come from."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from agentic_rag.domain import Document


class DocumentSource(Protocol):
    def load(self) -> list[Document]: ...


class MarkdownFolder:
    """Reads every Markdown file in a folder. The file name becomes the document id."""

    def __init__(self, folder: Path) -> None:
        self._folder = folder

    def load(self) -> list[Document]:
        if not self._folder.is_dir():
            raise FileNotFoundError(f"No such folder: {self._folder}")
        return [self._read(path) for path in sorted(self._folder.glob("*.md"))]

    @staticmethod
    def _read(path: Path) -> Document:
        text = path.read_text(encoding="utf-8")
        headings = (line[2:].strip() for line in text.splitlines() if line.startswith("# "))
        title = next(headings, path.stem.replace("-", " ").title())
        return Document(id=path.stem, title=title, text=text)
