"""Instructions rewritten from written feedback."""

from __future__ import annotations

from collections.abc import Sequence

import dspy

from agentic_rag.evaluation import Case, Metric, as_feedback
from agentic_rag.optimization.proposer import GeneralRuleProposer
from agentic_rag.optimization.selection import StepRotation
from agentic_rag.workflows import Workflow


class GepaOptimizer:
    """Runs a few questions, reads why they failed, rewrites one step, and tries again.

    GEPA keeps every version that is best on at least one validation question, so different
    strengths can survive side by side. This class plugs in two parts of our own: which step
    is rewritten next, and how the new text is written.
    """

    def __init__(
        self,
        metric: Metric,
        *,
        reflection_model: dspy.LM,
        steps: Sequence[str] = (),
        max_runs: int = 60,
        runs_per_reflection: int = 3,
        threads: int = 4,
    ) -> None:
        """`steps` limits the changes to these steps, for example `["write_answer"]`.

        `max_runs` is the budget: how many times a question may be answered and scored.
        """
        self._metric = metric
        self._reflection_model = reflection_model
        self._steps = tuple(steps)
        self._max_runs = max_runs
        self._runs_per_reflection = runs_per_reflection
        self._threads = threads

    def optimize(
        self, workflow: Workflow, train: Sequence[Case], validation: Sequence[Case]
    ) -> Workflow:
        """Return an improved copy. The original stays unchanged."""
        names = [name for name, _ in workflow.named_predictors()]
        optimizer = dspy.GEPA(
            metric=as_feedback(self._metric),
            reflection_lm=self._reflection_model,
            max_metric_calls=self._max_runs,
            reflection_minibatch_size=self._runs_per_reflection,
            instruction_proposer=GeneralRuleProposer(),
            component_selector=StepRotation.for_steps(names, self._steps),
            num_threads=self._threads,
        )
        improved: Workflow = optimizer.compile(
            workflow,
            trainset=[case.to_example() for case in train],
            valset=[case.to_example() for case in validation],
        )
        return improved
