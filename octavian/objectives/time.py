"""Mission final-time objective."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .._asset import vf
from .base import Objective, ObjectiveContext


@dataclass(frozen=True, slots=True)
class MinimizeTime(Objective):
    """Penalize the last phase's end time in mission units."""

    kind: str = field(default="time", init=False)

    def apply(self, problem: Any, context: ObjectiveContext) -> None:
        if self.weight == 0.0:
            return
        final = context.phases[-1]
        time = vf.Arguments(1).tolist()[0]
        final.asset_phase.addStateObjective(
            "Back",
            self.weight * time,
            [final.layout.time_column],
            [],
            [],
            AutoScale=1.0 / context.scaling.time_s,
        )


def minimize_total_time(weight: float = 1.0) -> MinimizeTime:
    """Create a total time-of-flight objective.

    Args:
        weight: Scalar weight applied by the solver backend.

    Returns:
        A time objective declaration.
    """
    return MinimizeTime(weight=float(weight))
