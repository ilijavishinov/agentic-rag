"""The common interface of all optimizers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import dspy

from agentic_rag.evaluation import Case
from agentic_rag.workflows import Workflow


class PromptOptimizer(ABC):
    """Takes a workflow and returns an improved copy. The original stays unchanged."""

    @abstractmethod
    def optimize(
        self, workflow: Workflow, train: Sequence[Case], validation: Sequence[Case]
    ) -> Workflow: ...


def to_examples(cases: Sequence[Case]) -> list[dspy.Example]:
    return [case.to_example() for case in cases]
