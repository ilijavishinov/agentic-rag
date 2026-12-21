"""Where documents come from."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Protocol

from agentic_rag.domain import Document


class DocumentSource(Protocol):
    def load(self) -> list[Document]: ...


class MarkdownFolder:
    """Reads every Markdown file in a folder. The file name becomes the document id.

    A file may start with a block between two `---` lines:

        effective: 2025-11-01       the first day on which it counts
        replaces: field-trips-2024  the file it takes over from
        access: medical, leads      who may read it, everyone if this is missing
    """

    def __init__(self, folder: Path) -> None:
        self._folder = folder

    def load(self) -> list[Document]:
        if not self._folder.is_dir():
            raise FileNotFoundError(f"No such folder: {self._folder}")
        return [self._read(path) for path in sorted(self._folder.glob("*.md"))]

    @staticmethod
    def _read(path: Path) -> Document:
        entries, text = _front_matter(path.read_text(encoding="utf-8"))
        # A misspelled `access` would make a restricted document public, so guessing is not safe.
        if unknown := set(entries) - {"effective", "replaces", "access"}:
            raise ValueError(f"{path.name} has unknown entries at the top: {sorted(unknown)}")
        if "access" in entries and not _words(entries["access"]):
            raise ValueError(f"{path.name} has an empty `access`. Remove the line or name a role.")
        headings = (line[2:].strip() for line in text.splitlines() if line.startswith("# "))
        title = next(headings, path.stem.replace("-", " ").title())
        return Document(
            id=path.stem,
            title=title,
            text=text,
            access=_words(entries.get("access", "")),
            valid_from=date.fromisoformat(day) if (day := entries.get("effective")) else None,
            replaces=entries.get("replaces", ""),
        )


def _front_matter(text: str) -> tuple[dict[str, str], str]:
    """Split a file into the entries at its top and the rest."""
    if not text.startswith("---\n"):
        return {}, text
    block, separator, rest = text[4:].partition("\n---\n")
    if not separator:
        raise ValueError("The block at the top of the file has no closing `---`")
    pairs = (line.partition(":") for line in block.splitlines() if line.strip())
    return {key.strip(): value.strip() for key, _, value in pairs}, rest.lstrip("\n")


def _words(text: str) -> tuple[str, ...]:
    return tuple(word.strip() for word in text.split(",") if word.strip())
