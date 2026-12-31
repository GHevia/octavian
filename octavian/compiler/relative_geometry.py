"""Evaluate relative geometry when scoring candidate trajectories."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ..constraints import (
    ApproachCone,
    Constraint,
    ConstraintReportContext,
    KeepOutSphere,
    LightingAngle,
    SolarPhaseAngle,
)
from ..phase import Phase

RelativeGeometryConstraint = KeepOutSphere | ApproachCone | LightingAngle | SolarPhaseAngle


def is_relative_geometry_constraint(constraint: Constraint) -> bool:
    """Return whether the supplied constraint targets relative geometry."""
    return constraint.family == "relative_geometry"


def relative_geometry_constraints(phase: Phase) -> tuple[RelativeGeometryConstraint, ...]:
    """Return the phase's relative-geometry constraints."""
    return tuple(
        constraint
        for constraint in phase.constraints
        if is_relative_geometry_constraint(constraint)
    )


def relative_constraint_report_rows(
    *,
    phase_name: str,
    constraint: RelativeGeometryConstraint,
    phase_traj: np.ndarray,
    solar_direction_at: Callable[[np.ndarray], np.ndarray] | None = None,
) -> list[dict[str, float | str | bool]]:
    """Evaluate a candidate relative trajectory with the declared geometry test."""
    trajectory = np.asarray(phase_traj, dtype=float)
    return constraint.report(
        ConstraintReportContext(
            phase_name=phase_name,
            phase_trajectory=trajectory,
            native_trajectory=trajectory,
            relative_trajectory=trajectory,
            layout=None,
            mu_m3ps2=0.0,
            solar_direction_at=solar_direction_at,
        )
    )
