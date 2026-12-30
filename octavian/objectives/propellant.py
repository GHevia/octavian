"""Propellant cost for a mass-carrying chain."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .base import Objective, ObjectiveContext


@dataclass(frozen=True, slots=True)
class MinimizePropellant(Objective):
    """Maximize final mass once, even for missions with multiple burns."""

    kind: str = field(default="propellant", init=False)

    def apply(self, problem: Any, context: ObjectiveContext) -> None:
        for phase in reversed(context.phases):
            if phase.is_powered:
                spacecraft = phase.phase.spacecraft
                phase.asset_phase.addValueObjective(
                    "Back",
                    phase.layout.state_indices("mass")[0],
                    -self.weight / max(float(spacecraft.initial_mass_kg), 1.0),
                )
                return
        raise ValueError("A propellant objective requires at least one powered phase.")


def minimize_propellant(weight: float = 1.0) -> MinimizePropellant:
    """Create a total propellant-use objective.

    The compiler applies this objective once, to the final mass state in the
    powered phase chain. This avoids double-counting mass across multiple burn
    phases while remaining equivalent to maximizing final spacecraft mass.

    Args:
        weight: Scalar weight applied by the solver backend.

    Returns:
        A propellant objective declaration.
    """
    return MinimizePropellant(weight=float(weight))
