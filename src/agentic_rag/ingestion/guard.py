"""Protection against emptying the store by accident."""

from __future__ import annotations

from dataclasses import dataclass


class MassDeletionError(RuntimeError):
    """Raised before anything is written, so the store is still intact."""


@dataclass(frozen=True, slots=True)
class DeletionGuard:
    """Stops a run that would delete a suspiciously large share of the documents.

    A wrong folder or a failed download looks exactly like "everything was deleted".
    Small stores are exempt, because there one file is already a large share.
    """

    max_share: float = 0.3
    min_documents: int = 5

    def check(self, *, stored: int, deleted: int) -> None:
        if stored < self.min_documents or deleted == 0:
            return
        share = deleted / stored
        if share > self.max_share:
            raise MassDeletionError(
                f"This run would delete {deleted} of {stored} documents ({share:.0%}, "
                f"limit {self.max_share:.0%}). Check the source folder, or allow it explicitly."
            )
