"""Distinguish explicit velocity targets from initial-guess anchors."""

from __future__ import annotations

import numpy as np

from ..astro.types import as_vec3
from ..events import normalize_boundary
from ..phase import Phase
from . import constraints


def explicit_velocity_target(phase: Phase, where: str) -> np.ndarray | None:
    """Return an explicitly constrained boundary velocity target from State constraints."""
    st = constraints.get_state_constraint(phase, where)
    if st is None:
        return None
    if "V" not in constraints.state_groups(st):
        return None
    st_val = constraints.state_boundary_value(st)
    if st_val is None:
        return None
    return as_vec3(st_val.v_mps)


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
    xf_state = constraints.get_state_constraint(phase, "Back")
    xf_pos = constraints.get_position_constraint(phase, "Back")
    xf_state_val = constraints.state_boundary_value(xf_state)
    xf_pos_val = constraints.position_boundary_value(xf_pos)

    if xf_state_val is not None:
        return as_vec3(xf_state_val.r_m), as_vec3(xf_state_val.v_mps)
    if phase.final_state is not None:
        return as_vec3(phase.final_state.r_m), as_vec3(phase.final_state.v_mps)
    if xf_pos_val is not None:
        return as_vec3(xf_pos_val), None
    return None


def departure_velocity(phase: Phase) -> np.ndarray:
    """Velocity before an initial impulse, shared by costing and reporting."""
    constraint = constraints.get_state_constraint(phase, "Front")
    initial = constraints.state_boundary_value(constraint) or phase.initial_state
    if initial is None:
        raise ValueError(
            "ImpulsiveDeltaV at mission start requires a desired initial velocity "
            "(State constraint or initial_state)."
        )
    return as_vec3(initial.v_mps)
