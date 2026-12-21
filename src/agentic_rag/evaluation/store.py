"""Keeping finished evaluations, so that a change can be compared with what was before."""

from __future__ import annotations

import secrets
from datetime import datetime
from itertools import islice
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from agentic_rag.evaluation.cases import Kind, Part
from agentic_rag.evaluation.evaluator import Report
from agentic_rag.records import RecordFolder


class EvaluationPlan(BaseModel):
    """What to evaluate, and with what."""

    model_config = ConfigDict(frozen=True)

    workflow: str
    part: Part = Part.HOLDOUT
    kind: Kind | None = None
    judge: bool = False


class EvaluationStore:
    """One readable file per evaluation. Like `TraceStore`, it is confidential."""

    def __init__(self, folder: Path) -> None:
        self._files = RecordFolder(folder)

    def save(self, plan: EvaluationPlan, report: Report, *, setup: str, prompts: str = "") -> str:
        """`setup` describes the search, `prompts` names the file with optimized prompts."""
        report_id, now = secrets.token_hex(4), datetime.now()
        rows = [row.to_json() for row in report.rows]
        record = {
            "id": report_id,
            "finished_at": now.isoformat(timespec="seconds"),
            **plan.model_dump(mode="json"),
            "setup": setup,
            "prompts": prompts,
            "questions": len(rows),
            "score": report.score,
            "calls": sum(row["calls"] for row in rows),
            "saved_calls": sum(row["saved_calls"] for row in rows),
            "rows": rows,
        }
        self._files.write(report_id, now, record)
        return report_id

    def recent(self, limit: int = 20) -> list[dict[str, Any]]:
        """The last reports without their questions, newest first."""
        return [
            {key: value for key, value in record.items() if key != "rows"}
            for _, record in islice(self._files.newest(), limit)
        ]

    def get(self, report_id: str) -> dict[str, Any] | None:
        """One report with every question and its steps."""
        path = self._files.find(report_id)
        return self._files.read(path) if path else None
