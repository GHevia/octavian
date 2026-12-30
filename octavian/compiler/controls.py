"""Apply limits for Octavian's built-in thrust and Euler-rate controls."""

from typing import Any

import numpy as np

from ..coordinates import StateLayout
from ..dynamics.propulsion import is_powered_phase, thrust_control_for_phase
from ..phase import Phase


def apply_control_constraints(
    asset_phase: Any,
    phase: Phase,
    layout: StateLayout,
    *,
    fix_initial_attitude: bool,
) -> None:
    """Apply throttle, Euler-angle, and kinematic slew-rate bounds."""
    control = thrust_control_for_phase(phase)
    if is_powered_phase(phase):
        if layout.has_control_group("thrust"):
            asset_phase.addUpperNormBound("Path", "U", 1.0)
        elif layout.has_control_group("throttle"):
            asset_phase.addLUVarBound("Path", "Throttle", 0.0, 1.0)

    if not control.carries_attitude or not layout.has_control_group("attitude_rate"):
        return
    if fix_initial_attitude:
        asset_phase.addBoundaryValue(
            "Front",
            ["Attitude"],
            np.asarray(control.initial_angles_rad, dtype=float),
        )
    asset_phase.addUpperSquaredNormBound(
        "Path",
        "SlewControl",
        1.0,
    )
    for group, bounds in (
        ("Yaw", control.yaw_bounds_rad),
        ("Pitch", control.pitch_bounds_rad),
        ("Roll", control.roll_bounds_rad),
    ):
        asset_phase.addLUVarBound("Path", group, float(bounds[0]), float(bounds[1]))
