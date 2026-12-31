"""Mission costs and their public factories."""

from collections.abc import Sequence

from .base import Objective, ObjectiveContext
from .delta_v import MinimizeDeltaV, minimize_total_delta_v
from .propellant import MinimizePropellant, minimize_propellant
from .time import MinimizeTime, minimize_total_time

__all__ = [
    "Objective",
    "ObjectiveContext",
    "MinimizeDeltaV",
    "MinimizeTime",
    "MinimizePropellant",
    "minimize_total_delta_v",
    "minimize_total_time",
    "minimize_propellant",
]


def resolve_objectives(objectives: Sequence[Objective], w_time: float) -> tuple[Objective, ...]:
    """Resolve legacy declarations and defaults while preserving explicit zero weights."""
    costs: dict[str, Objective] = {}
    for objective in objectives:
        if not isinstance(objective, Objective):
            raise TypeError("Mission objectives must implement Objective.apply")
        if type(objective).apply is Objective.apply:
            # Legacy Objective(kind=...) declarations predate concrete cost classes.
            factories = {
                "delta_v": minimize_total_delta_v,
                "time": minimize_total_time,
                "propellant": minimize_propellant,
            }
            factory = factories.get(objective.kind)
            if factory is None:
                raise ValueError(f"Unsupported objective {objective.kind!r}")
            objective = factory(objective.weight)
        if objective.kind in costs:
            raise ValueError(
                f"Duplicate objective {objective.kind!r}. Specify one weight per objective kind."
            )
        costs[objective.kind] = objective
    if not costs:
        costs["delta_v"] = minimize_total_delta_v()
    if w_time and "time" not in costs:
        costs["time"] = minimize_total_time(w_time)
    return tuple(costs.values())
