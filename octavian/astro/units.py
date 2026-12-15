"""Dimensional scaling helpers for ASSET-backed solves."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..coordinates import SolverScaling
from ..specs import BoundaryState


def default_scaling(spec: Any) -> SolverScaling:
    """Choose characteristic units for a dimensional solver problem.

    An explicit ``spec.scaling`` declaration wins. Otherwise the legacy
    endpoint-derived length, velocity, and time rules are preserved, with an
    optional mass scale read from ``mass_unit_kg``.
    """
    scaling = getattr(spec, "scaling", None)
    if scaling is not None:
        if not isinstance(scaling, SolverScaling):
            raise TypeError("scaling must be a SolverScaling instance")
        return scaling

    return endpoint_scaling(
        spec.x0,
        spec.xf,
        getattr(spec, "tf_bounds_s", (0.0, 20.0)),
        mass_kg=float(getattr(spec, "mass_unit_kg", None) or 1.0),
        length_m=getattr(spec, "r_unit_m", None),
        velocity_mps=getattr(spec, "v_unit_mps", None),
        time_s=getattr(spec, "t_unit_s", None),
    )


def endpoint_scaling(
    initial: BoundaryState,
    final: BoundaryState,
    time_bounds: tuple[float, float],
    *,
    scaling: SolverScaling | None = None,
    mass_kg: float = 1.0,
    length_m: float | None = None,
    velocity_mps: float | None = None,
    time_s: float | None = None,
) -> SolverScaling:
    """Derive missing units from endpoint magnitudes and the mean final time."""
    if scaling is not None:
        if not isinstance(scaling, SolverScaling):
            raise TypeError("scaling must be a SolverScaling instance")
        return scaling
    if length_m is None:
        length_m = max(np.linalg.norm(initial.r_m), np.linalg.norm(final.r_m), 1.0)
    if velocity_mps is None:
        velocity_mps = max(np.linalg.norm(initial.v_mps), np.linalg.norm(final.v_mps), 1.0)
    if time_s is None:
        lower, upper = map(float, time_bounds)
        mean_time = 0.5 * (lower + upper)
        time_s = max(mean_time / 10.0, 1.0)
    return SolverScaling(length_m, velocity_mps, time_s, mass_kg)


def default_units(spec: Any) -> tuple[float, float, float]:
    """Choose default dimensional units for solver auto-scaling.

    Args:
        spec: Object with boundary states ``x0`` and ``xf`` and optional unit
            overrides such as ``r_unit_m``, ``v_unit_mps``, and ``t_unit_s``.

    Returns:
        A tuple ``(r_unit_m, v_unit_mps, t_unit_s)`` suitable for ASSET phase
        scaling.
    """
    scaling = default_scaling(spec)
    return scaling.length_m, scaling.velocity_mps, scaling.time_s
