"""Writing the next version of an instruction for GEPA."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

import dspy


class RewriteSignature(dspy.Signature):  # type: ignore[misc]
    """Improve the instruction of one step in a question-answering system.

    Compare the runs with their feedback and find the habit that caused the failures. The
    feedback is about the final answer, so first decide whether this step caused the problem.
    Keep what already works. Write rules that hold for any question: never mention a name, a
    number or a topic from the runs, because the next questions will be different."""

    current_instruction: str = dspy.InputField()
    runs: str = dspy.InputField(desc="Inputs and outputs of this step, with feedback")
    word_limit: int = dspy.InputField()
    diagnosis: str = dspy.OutputField(desc="What goes wrong and why, in one to three sentences")
    new_instruction: str = dspy.OutputField(desc="The complete text that replaces the old one")


class GeneralRuleProposer:
    """Asks for short, general rules.

    Left alone, a model tends to copy facts from the failed questions into the prompt. That
    raises the training score and helps nobody else. The limit on length works against the
    slow growth of prompts over many rounds.
    """

    def __init__(self, *, max_words: int = 200, max_run_length: int = 3000) -> None:
        self._max_words = max_words
        self._max_run_length = max_run_length
        self._rewrite = dspy.Predict(RewriteSignature)

    def __call__(
        self,
        candidate: Mapping[str, str],
        reflective_dataset: Mapping[str, Sequence[Mapping[str, Any]]],
        components_to_update: Sequence[str],
    ) -> dict[str, str]:
        """The signature is given by GEPA. Returns new texts for the named predictors."""
        return {
            name: self._improve(candidate[name], reflective_dataset[name])
            for name in components_to_update
            if reflective_dataset.get(name)
        }

    def _improve(self, instruction: str, runs: Sequence[Mapping[str, Any]]) -> str:
        result = self._rewrite(
            current_instruction=instruction,
            runs="\n\n".join(self._render(number, run) for number, run in enumerate(runs, 1)),
            word_limit=self._max_words,
        )
        proposal = result.new_instruction.strip()
        # Some tolerance, because models count words badly.
        acceptable = 0 < len(proposal.split()) <= self._max_words * 1.25
        return proposal if acceptable else instruction

    def _render(self, number: int, run: Mapping[str, Any]) -> str:
        # The feedback is kept apart, so that a long input can never push it out.
        details = {key: value for key, value in run.items() if key != "Feedback"}
        text = json.dumps(details, ensure_ascii=False, indent=1, default=str)
        return f"Run {number}:\n{text[: self._max_run_length]}\nFeedback: {run.get('Feedback')}"
