"""Instructions and examples, chosen together by a search."""

from __future__ import annotations

from collections.abc import Sequence

import dspy

from agentic_rag.evaluation import Case, Metric, as_score
from agentic_rag.optimization.base import PromptOptimizer, to_examples
from agentic_rag.workflows import Workflow


class MiproOptimizer(PromptOptimizer):
    """Writes several instructions per step, then tries combinations with examples.

    It learns which combinations score well and tries similar ones next. It only sees
    scores, not reasons.
    """

    def __init__(
        self,
        metric: Metric,
        *,
        task_model: dspy.LM,
        prompt_model: dspy.LM,
        candidates: int = 3,
        trials: int = 6,
        max_examples: int = 2,
        threshold: float = 0.9,
        threads: int = 4,
    ) -> None:
        self._metric = metric
        self._task_model = task_model
        self._prompt_model = prompt_model
        self._candidates = candidates
        self._trials = trials
        self._max_examples = max_examples
        self._threshold = threshold
        self._threads = threads

    def optimize(
        self, workflow: Workflow, train: Sequence[Case], validation: Sequence[Case]
    ) -> Workflow:
        optimizer = dspy.MIPROv2(
            metric=as_score(self._metric),
            metric_threshold=self._threshold,
            task_model=self._task_model,
            prompt_model=self._prompt_model,
            auto=None,
            num_candidates=self._candidates,
            max_bootstrapped_demos=self._max_examples,
            max_labeled_demos=0,
            num_threads=self._threads,
        )
        improved: Workflow = optimizer.compile(
            workflow,
            trainset=to_examples(train),
            valset=to_examples(validation),
            num_trials=self._trials,
            minibatch=False,  # The validation set is small enough to use in full every time.
        )
        return improved
