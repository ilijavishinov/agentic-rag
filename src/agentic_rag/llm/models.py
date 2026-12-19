"""Builds the language models the application uses."""

from __future__ import annotations

from enum import StrEnum

import dspy

from agentic_rag.llm.claude_code import PROVIDER, ClaudeCodeEngine, ClaudeCodeOptions
from agentic_rag.llm.ledger import CallLedger


class Effort(StrEnum):
    """How hard the model thinks before it answers."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class LanguageModels:
    """One model name, offered at different effort levels.

    Most steps are short and run at low effort. Judging an answer needs more care, and
    rewriting a prompt needs the most. All models share one ledger.
    """

    def __init__(
        self,
        model: str = "claude-sonnet-5-5",
        *,
        ledger: CallLedger | None = None,
        cache: bool = True,
    ) -> None:
        self.ledger = ledger or CallLedger()
        self._model = model
        self._cache = cache
        self._built: dict[Effort, dspy.LM] = {}

    def at(self, effort: Effort) -> dspy.LM:
        """The model at this effort level. Built once, on first use."""
        if effort not in self._built:
            engine = ClaudeCodeEngine(ClaudeCodeOptions(effort=effort.value), self.ledger)
            # The effort is part of the name because DSPy's cache key contains the name.
            # Without it, a low-effort reply would be served to a high-effort request.
            name = f"{PROVIDER}/{effort.value}/{self._model}"
            self._built[effort] = dspy.LM(
                name, engine=engine, async_engine=None, cache=self._cache, num_retries=2
            )
        return self._built[effort]
