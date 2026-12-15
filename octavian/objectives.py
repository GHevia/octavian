"""Objective declarations for missions."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Objective:
    """Base class for user-facing mission objectives."""

    kind: str
    weight: float = 1.0

    def __post_init__(self) -> None:
        if float(self.weight) < 0.0:
            raise ValueError("Objective weight must be non-negative.")


@dataclass(frozen=True, slots=True)
class MinimizeDeltaV(Objective):
    """Minimize the sum of impulsive maneuver magnitudes."""

    kind: str = "delta_v"


@dataclass(frozen=True, slots=True)
class MinimizeTime(Objective):
    """Minimize total time of flight."""

    kind: str = "time"


@dataclass(frozen=True, slots=True)
class MinimizePropellant(Objective):
    """Minimize propellant consumed by finite-thrust phases."""

    kind: str = "propellant"


def minimize_total_delta_v(weight: float = 1.0) -> MinimizeDeltaV:
    """Create a total delta-v objective.

    Args:
        weight: Scalar weight applied by the solver backend.

    Returns:
        A delta-v objective declaration.
    """
    return MinimizeDeltaV(weight=float(weight))


def minimize_total_time(weight: float = 1.0) -> MinimizeTime:
    """Create a total time-of-flight objective.

    Args:
        weight: Scalar weight applied by the solver backend.

    Returns:
        A time objective declaration.
    """
    return MinimizeTime(weight=float(weight))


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


@dataclass(frozen=True, slots=True)
class ObjectiveWeights:
    """Resolved costs shared by both solver backends."""

    minimize_dv: bool
    dv_weight: float
    minimize_time: bool
    time_weight: float
    propellant_weight: float | None


def resolve_objectives(objectives: Sequence[Objective], w_time: float) -> ObjectiveWeights:
    """Use the first declaration of each cost, keeping explicit zero weights."""
    weights: dict[str, float] = {}
    for objective in objectives:
        weights.setdefault(objective.kind, float(objective.weight))
    return ObjectiveWeights(
        minimize_dv=not objectives or "delta_v" in weights,
        dv_weight=weights.get("delta_v", 1.0),
        minimize_time="time" in weights or bool(w_time),
        time_weight=weights.get("time", float(w_time)),
        propellant_weight=weights.get("propellant"),
    )
