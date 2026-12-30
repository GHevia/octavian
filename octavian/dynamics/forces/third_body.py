"""Sample third-body positions and evaluate differential acceleration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..._interpolation import bounded_query_times
from ...bodies import MOON, SUN

SUN_MU_M3PS2 = SUN.mu_m3ps2
MOON_MU_M3PS2 = MOON.mu_m3ps2


@dataclass(frozen=True)
class ThirdBodyTable:
    """Interpolated third-body ephemeris used by ASSET dynamics.

    Attributes:
        name: Normalized body name, currently ``"sun"`` or ``"moon"``.
        mu_m3ps2: Gravitational parameter for the third body in SI units.
        position_table: ASSET vector function that returns the body's
            Earth-centered position in meters at the current phase time.
        times_s: Optional numeric sample times used for result conversion.
        positions_eci_m: Optional numeric positions paired with ``times_s``.
    """

    name: str
    mu_m3ps2: float
    position_table: Any
    times_s: NDArray[np.float64] | None = None
    positions_eci_m: NDArray[np.float64] | None = None

    def position_at(self, time_s: float) -> NDArray[np.float64]:
        """Interpolate position, clipping endpoint time roundoff up to 1e-8 s."""
        if self.times_s is None or self.positions_eci_m is None:
            raise ValueError(f"ThirdBodyTable {self.name!r} does not contain numeric samples")
        times = np.asarray(self.times_s, dtype=float)
        positions = np.asarray(self.positions_eci_m, dtype=float)
        time_s = float(bounded_query_times(time_s, times, quantity=f"{self.name} position"))
        return np.asarray(
            [np.interp(float(time_s), times, positions[:, component]) for component in range(3)],
            dtype=float,
        )


def third_body_acceleration_components(
    spacecraft_position_m,
    body_position_m,
    *,
    mu_m3ps2: float,
):
    """Return third-body acceleration in an Earth-centered frame.

    The expression includes both the third body's gravity on the spacecraft
    and the same body's gravity on the Earth-centered frame origin. It mirrors
    the ASSET vector-function implementation used by coast and burn EOMs.
    """
    rx, ry, rz = [float(component) for component in spacecraft_position_m]
    bx, by, bz = [float(component) for component in body_position_m]

    rel_x = bx - rx
    rel_y = by - ry
    rel_z = bz - rz
    rel_radius = (rel_x * rel_x + rel_y * rel_y + rel_z * rel_z) ** 0.5
    body_radius = (bx * bx + by * by + bz * bz) ** 0.5

    mu = float(mu_m3ps2)
    return (
        mu * (rel_x / rel_radius**3 - bx / body_radius**3),
        mu * (rel_y / rel_radius**3 - by / body_radius**3),
        mu * (rel_z / rel_radius**3 - bz / body_radius**3),
    )


def _third_body_acceleration(position_vec, body_position_vec, *, mu_m3ps2: float):
    """Return third-body acceleration in an Earth-centered ASSET expression.

    The spacecraft feels gravity from the third body at ``body - spacecraft``.
    Because Octavian's frame is Earth-centered and non-inertial under the third
    body's pull, the acceleration of the Earth-centered frame origin is
    subtracted as ``body / |body|^3``.
    """
    relative_to_spacecraft = body_position_vec - position_vec
    spacecraft_acceleration = relative_to_spacecraft.normalized_power3()
    frame_origin_acceleration = body_position_vec.normalized_power3()
    return float(mu_m3ps2) * (spacecraft_acceleration - frame_origin_acceleration)
