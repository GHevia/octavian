"""Resolve impulse and endpoint semantics for constraints, costs, seeding and reporting."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..astro.types import as_vec3
from ..constraints import state
from ..events import normalize_boundary
from ..phase import Phase
from ..variables import ImpulsiveDeltaV
from . import constraints


def explicit_velocity_target(phase: Phase, where: str) -> np.ndarray | None:
    """Return an explicitly constrained boundary velocity target from State constraints."""
    target = constraints.get_state_constraint(phase, where)
    if target is None or "V" not in target.groups:
        return None
    return as_vec3(target.x.v_mps)


def guess_velocity_target(phase: Phase, where: str) -> np.ndarray | None:
    """Return the best available boundary velocity anchor for guess construction."""
    location = normalize_boundary(where)
    explicit_target = explicit_velocity_target(phase, location)
    if explicit_target is not None:
        return explicit_target
    if location == "Front" and phase.initial_state is not None:
        return as_vec3(phase.initial_state.v_mps)
    if location == "Back" and phase.final_state is not None:
        return as_vec3(phase.final_state.v_mps)
    return None


def terminal_target(phase: Phase) -> tuple[np.ndarray, np.ndarray | None] | None:
    """Return the phase's terminal position target and optional velocity target."""
    target = constraints.boundary_state(phase, "Back") or phase.final_state
    if target is not None:
        return as_vec3(target.r_m), as_vec3(target.v_mps)
    position = constraints.get_position_constraint(phase, "Back")
    if position is not None:
        return as_vec3(position.r_m), None
    return None


def departure_velocity(phase: Phase) -> np.ndarray:
    """Velocity before an initial impulse, shared by costing and reporting."""
    initial = constraints.boundary_state(phase, "Front") or phase.initial_state
    if initial is None:
        raise ValueError(
            "ImpulsiveDeltaV at mission start requires a desired initial velocity "
            "(State constraint or initial_state)."
        )
    return as_vec3(initial.v_mps)


@dataclass(frozen=True, slots=True)
class ResolvedBoundary:
    """How one endpoint handles velocity during this solve."""

    has_impulse: bool
    is_link_impulse: bool = False
    reference_velocity_mps: np.ndarray | None = None

    @property
    def releases_velocity(self) -> bool:
        # An impulsive link permits a discontinuity between phases. A specified
        # outgoing state on that link still constrains the next phase directly.
        return self.has_impulse and not self.is_link_impulse


@dataclass(frozen=True, slots=True)
class PhaseBoundaries:
    """Front and back decisions for a single phase."""

    front: ResolvedBoundary
    back: ResolvedBoundary

    def fixed_groups(self, where: str, requested: tuple[str, ...]) -> tuple[str, ...]:
        """Keep position and time fixed when velocity defines an impulse cost."""
        if where == "Path":
            return requested
        boundary = self.front if where == "Front" else self.back
        if boundary.releases_velocity:
            return tuple(group for group in requested if group != "V")
        return requested


def resolve_boundaries(phase: Phase, index: int) -> PhaseBoundaries:
    """Choose velocity references once. A final guess alone is never a velocity cost."""
    front_impulse = phase.has_impulse("Front")
    back_impulse = phase.has_impulse("Back")
    linked = phase.previous is not None and phase.link is not None and phase.link.is_impulsive()
    initial = departure_velocity(phase) if index == 0 and front_impulse else None
    target = explicit_velocity_target(phase, "Back") if back_impulse else None
    return PhaseBoundaries(
        front=ResolvedBoundary(front_impulse, front_impulse and linked, initial),
        back=ResolvedBoundary(back_impulse, reference_velocity_mps=target),
    )


def expand_legacy_transfer(phases: list[Phase]) -> None:
    """Support the old bare rendezvous shorthand on resolved copies only.

    New builders already supply the endpoints and impulse variables. Hand-built
    coast phases keep their seed anchors independent of boundary constraints.
    """
    if len(phases) not in (1, 2):
        return
    first, last = phases[0], phases[-1]
    if last.mode.lower() not in ("transfer", "rendezvous"):
        return
    if any(phase.constraints or phase.variables for phase in phases):
        return
    if first.initial_state is None or last.final_state is None:
        raise ValueError("A bare rendezvous requires initial_state and final_state.")
    first.constraints.append(state(first.initial_state, where="Front", groups=("R", "V", "t")))
    last.constraints.append(state(last.final_state, where="Back"))
    if not last.events:
        if first is last or (last.link is not None and last.link.is_impulsive()):
            last.variables.append(ImpulsiveDeltaV(where="Front"))
        last.variables.append(ImpulsiveDeltaV(where="Back"))
    if first is not last and last.previous is not first:
        raise ValueError("A precoast rendezvous must reference its preceding coast.")
