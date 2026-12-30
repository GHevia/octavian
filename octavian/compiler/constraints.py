"""Apply declared constraints, locate boundary targets and build post-impulse shells."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace
from typing import Any

from ..constraints import (
    Constraint,
    ConstraintApplicationContext,
    OrbitalElementConstraint,
    Position,
    State,
)
from ..constraints.base import _normalize_where
from ..events import normalize_boundary
from ..links import impulsive as impulsive_link
from ..phase import Phase
from ..specs import BoundaryState
from ..variables import ImpulsiveDeltaV


def apply_constraints(
    asset_phase: Any,
    constraints: Iterable[Constraint],
    context: ConstraintApplicationContext,
) -> None:
    """Apply phase constraints without a central concrete-type registry."""
    for constraint in constraints:
        constraint.apply(asset_phase, context)


def get_state_constraint(phase: Phase, where: str) -> State | None:
    """Find the first Cartesian state target at the given boundary."""
    location = normalize_boundary(where)
    for constraint in phase.constraints:
        if isinstance(constraint, State) and constraint.where == location:
            return constraint
    return None


def boundary_state(phase: Phase, where: str) -> BoundaryState | None:
    """Return the state that can anchor a trajectory guess at this boundary."""
    target = get_state_constraint(phase, where)
    return target.x if target is not None else None


def get_position_constraint(phase: Phase, where: str) -> Position | None:
    """Find the first position-only target at the given boundary."""
    location = normalize_boundary(where)
    for constraint in phase.constraints:
        if isinstance(constraint, Position) and constraint.where == location:
            return constraint
    return None


def orbital_element_constraints(
    phase: Phase, where: str | None = None
) -> tuple[OrbitalElementConstraint, ...]:
    """Return orbital-element constraints, optionally filtered by boundary.

    ``where`` accepts the same user-facing spelling variants used elsewhere in
    the composable backend: front/start, back/end, and path/all.
    """
    expected_where = _normalize_where(where) if where is not None else None
    matches: list[OrbitalElementConstraint] = []
    for constraint in phase.constraints:
        if not isinstance(constraint, OrbitalElementConstraint):
            continue
        if expected_where is not None and constraint.where != expected_where:
            continue
        matches.append(constraint)
    return tuple(matches)


def make_terminal_shell(last_phase: Phase) -> tuple[Phase, Phase] | None:
    """Create an internal post-burn shell phase for terminal orbital targets.

    A back-boundary impulse changes terminal velocity after the phase dynamics
    finish. Orbital-element constraints should see that post-impulse state, so
    the compiler inserts a short shell phase with a front impulse and moves the
    terminal orbital-element constraints onto that shell.
    """
    if not _has_terminal_post_burn_orbital_target(last_phase):
        return None

    moved_constraints = list(orbital_element_constraints(last_phase, "Back"))
    compile_last = replace(
        last_phase,
        constraints=[
            constraint
            for constraint in (last_phase.constraints or [])
            if constraint not in moved_constraints
        ],
        variables=[
            variable
            for variable in (last_phase.variables or [])
            if not (isinstance(variable, ImpulsiveDeltaV) and variable.where == "Back")
        ],
    )
    shell_phase = Phase(
        name=f"{last_phase.name}_post_burn",
        mode="coast",
        spacecraft=last_phase.spacecraft,
        dynamics=last_phase.dynamics,
        previous=last_phase,
        link=impulsive_link(name="post_burn"),
        tof_bounds_s=(0.1, 1.0),
        tof_is_relative=True,
        constraints=[replace(constraint, where="Front") for constraint in moved_constraints],
        variables=[ImpulsiveDeltaV(where="Front")],
    )
    return compile_last, shell_phase


def _has_terminal_post_burn_orbital_target(phase: Phase) -> bool:
    """Return whether a terminal shell is needed after a back impulse."""
    return phase.has_impulse("Back") and bool(orbital_element_constraints(phase, "Back"))
