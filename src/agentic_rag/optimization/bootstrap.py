"""Few-shot examples taken from the workflow's own successful runs."""

from __future__ import annotations

from collections.abc import Sequence

import dspy

from agentic_rag.evaluation import Case, Metric, as_score
from agentic_rag.optimization.base import PromptOptimizer, to_examples
from agentic_rag.workflows import Workflow


class BootstrapOptimizer(PromptOptimizer):
    """Runs the training questions and keeps the steps of good runs as examples.

    Instructions stay the same. This is the cheapest optimizer and a good first try. It does
    not use the validation questions.
    """

    def __init__(self, metric: Metric, *, max_examples: int = 2, threshold: float = 0.9) -> None:
        self._metric = metric
        self._max_examples = max_examples
        self._threshold = threshold

    def optimize(
        self, workflow: Workflow, train: Sequence[Case], validation: Sequence[Case]
    ) -> Workflow:
        optimizer = dspy.BootstrapFewShot(
            metric=as_score(self._metric),
            metric_threshold=self._threshold,
            max_bootstrapped_demos=self._max_examples,
            # Labeled examples would be the raw questions, which do not fit the input and
            # output fields of the inner steps.
            max_labeled_demos=0,
        )
        improved: Workflow = optimizer.compile(workflow, trainset=to_examples(train))
        return improved
