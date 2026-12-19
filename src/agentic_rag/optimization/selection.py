"""Deciding which step GEPA rewrites next."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Self


class StepRotation:
    """Takes turns through a fixed list of steps. Steps outside the list never change.

    Use it to spend the budget where the problem is. If the search already finds everything,
    for example, there is no point in rewriting the planner.
    """

    def __init__(self, predictor_names: Sequence[str]) -> None:
        if not predictor_names:
            raise ValueError("There must be at least one step to optimize")
        self._names = tuple(predictor_names)
        self._turn = 0

    @classmethod
    def for_steps(cls, predictor_names: Sequence[str], steps: Sequence[str]) -> Self:
        """Select predictors by step name: `write_answer` matches `write_answer.predict`.

        An empty `steps` selects all of them.
        """
        unknown = [step for step in steps if not any(_belongs(n, step) for n in predictor_names)]
        if unknown:
            raise ValueError(f"Unknown steps {unknown}. Available: {list(predictor_names)}")
        chosen = [n for n in predictor_names if not steps or any(_belongs(n, s) for s in steps)]
        return cls(chosen)

    def __call__(
        self,
        state: Any,
        trajectories: list[Any],
        subsample_scores: list[float],
        candidate_idx: int,
        candidate: dict[str, str],
    ) -> list[str]:
        """The signature is given by GEPA. Returns the predictors to rewrite now."""
        name = self._names[self._turn % len(self._names)]
        self._turn += 1
        return [name]


def _belongs(predictor_name: str, step: str) -> bool:
    return step in predictor_name.split(".") or predictor_name == step
