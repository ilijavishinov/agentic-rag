"""Keeping things as readable files: one JSON file each, the newest last in the folder.

A database would be faster, but these files can be opened in an editor, searched with `grep` and
deleted one by one. There are hundreds of them, not millions.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class RecordFolder:
    def __init__(self, folder: Path) -> None:
        self._folder = folder

    def write(self, record_id: str, moment: datetime, record: dict[str, Any]) -> Path:
        """Create the file, or replace the one with the same id and moment."""
        self._folder.mkdir(parents=True, exist_ok=True)
        path = self._folder / f"{moment:%Y-%m-%d_%H-%M-%S}_{record_id}.json"
        # Nobody ever sees half a file: it gets its name when it is complete.
        unfinished = path.with_suffix(".tmp")
        unfinished.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(unfinished, path)
        return path

    def find(self, record_id: str) -> Path | None:
        """Ids come from web requests, so only plain ones may become part of a pattern."""
        if not (record_id.isascii() and record_id.isalnum()):
            return None
        return next(self._folder.glob(f"*_{record_id}.json"), None)

    def newest(self) -> Iterator[tuple[Path, dict[str, Any]]]:
        """Newest first, read one by one. A damaged file is skipped, not fatal."""
        for path in sorted(self._folder.glob("*.json"), reverse=True):
            record = self.read(path)
            if record is not None:
                yield path, record

    @staticmethod
    def read(path: Path) -> dict[str, Any] | None:
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            logger.warning("Skipping %s: %s", path, error)
            return None
        return record if isinstance(record, dict) else None
