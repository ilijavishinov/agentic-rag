"""What every model call has in common."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, ClassVar, Self

import dspy


@dataclass(frozen=True, slots=True)
class StepSettings:
    """The model and the output format of one step. `None` means the DSPy default."""

    lm: dspy.LM | None = None
    adapter: dspy.Adapter | None = None

    @contextmanager
    def active(self) -> Iterator[None]:
        overrides = {"lm": self.lm, "adapter": self.adapter}
        with dspy.context(**{key: value for key, value in overrides.items() if value is not None}):
            yield

    def __deepcopy__(self, memo: dict[int, Any]) -> Self:
        # Optimizers copy programs many times. The model connection must stay the same one.
        return self


class Step(dspy.Module):  # type: ignore[misc]
    """One model call: a typed signature plus the settings it runs with.

    Subclasses set `signature` and write a `forward` that takes and returns plain Python
    types. Workflows therefore never deal with prompts. Optimizers see `self.predict` and
    may change its instructions and examples.
    """

    signature: ClassVar[type[dspy.Signature]]
    reason_first: ClassVar[bool] = False
    """Let the model write down its reasoning before the result."""

    def __init__(self, settings: StepSettings | None = None) -> None:
        super().__init__()
        self._settings = settings or StepSettings()
        build = dspy.ChainOfThought if self.reason_first else dspy.Predict
        self.predict = build(self.signature)

    def ask(self, **inputs: Any) -> dspy.Prediction:
        with self._settings.active():
            return self.predict(**inputs)

    def describe(self, **inputs: Any) -> str | None:
        """A short progress message for the user, or `None` to stay silent.

        Called with the same arguments as `forward`, just before it runs.
        """
        return None
