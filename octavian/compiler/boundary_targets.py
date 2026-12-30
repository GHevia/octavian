"""Distinguish explicit velocity targets from initial-guess anchors."""

from __future__ import annotations

import numpy as np

from ..astro.types import as_vec3
from ..events import normalize_boundary
from ..phase import Phase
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
