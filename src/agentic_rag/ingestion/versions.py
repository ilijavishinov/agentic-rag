"""Working out until when each document counts."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import replace
from datetime import date

from agentic_rag.domain import Document

logger = logging.getLogger(__name__)


def with_validity(documents: Sequence[Document]) -> list[Document]:
    """End each replaced document on the day its successor starts.

    Old versions stay in the index with their dates instead of being deleted. A search for today
    skips them, a search for an earlier day finds them, and a version that is announced for next
    year does not count before it starts.
    """
    known = {document.id for document in documents}
    ends: dict[str, date] = {}
    for new in documents:
        if not new.replaces:
            continue
        if new.valid_from is None:
            raise ValueError(f"{new.id} replaces {new.replaces}, so it needs an `effective` date")
        if new.replaces not in known:
            logger.warning("%s replaces %s, which does not exist", new.id, new.replaces)
        ends[new.replaces] = min(new.valid_from, ends.get(new.replaces, new.valid_from))
    return [replace(document, valid_until=ends.get(document.id)) for document in documents]
