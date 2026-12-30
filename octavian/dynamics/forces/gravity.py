"""Combine central gravity, harmonics and perturbing bodies."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..._asset import vf
from ...gravity import SphericalHarmonics
from .third_body import ThirdBodyTable, _third_body_acceleration, third_body_acceleration_components


def _point_mass_acceleration(position_vec, mu_m3ps2: float):
    """Return central-body point-mass acceleration for an ASSET position vector.

    ASSET vector objects expose ``normalized_power3()``, which evaluates
    ``r / |r|^3``. Multiplying by ``-mu`` gives the standard two-body
    acceleration toward the frame origin.
    """
    return (-float(mu_m3ps2)) * position_vec.normalized_power3()


def j2_acceleration_components(
    position_m,
    *,
    mu_m3ps2: float,
    radius_m: float = 6_378_136.3,
    j2: float = 1.08262668e-3,
):
    """Return the Cartesian J2 acceleration components for an ECI position.

    This follows the standard oblate-body acceleration model used by the ASSET
    vector-function implementation below, and is intentionally numpy-free so it
    can be used in lightweight validation tests.
    """
    x, y, z = [float(component) for component in position_m]
    radius_sq = x * x + y * y + z * z
    radius = radius_sq**0.5
    z_sq_over_r_sq = (z * z) / radius_sq
    scale = 1.5 * float(j2) * float(mu_m3ps2) * (float(radius_m) ** 2) / (radius**5)
    common_xy = 5.0 * z_sq_over_r_sq - 1.0
    z_term = 5.0 * z_sq_over_r_sq - 3.0
    return (
        scale * x * common_xy,
        scale * y * common_xy,
        scale * z * z_term,
    )


def _j2_acceleration(position_vec, *, mu_m3ps2: float, radius_m: float, j2: float):
    """Return J2 acceleration as an ASSET vector-function expression.

    This mirrors :func:`j2_acceleration_components`, but it is built from ASSET
    symbolic vector operations so it can be embedded directly in an ODE.
    """
    radius_sq = position_vec.dot(position_vec)
    radius = position_vec.norm()
    z = position_vec[2]
    z_sq_over_r_sq = (z * z) / radius_sq
    scale = 1.5 * float(j2) * float(mu_m3ps2) * (float(radius_m) ** 2) / (radius**5)
    common_xy = 5.0 * z_sq_over_r_sq - 1.0
    z_term = 5.0 * z_sq_over_r_sq - 3.0
    return vf.stack(
        [
            scale * position_vec[0] * common_xy,
            scale * position_vec[1] * common_xy,
            scale * z * z_term,
        ]
    )


def gravity_acceleration_components(
    position_m: ArrayLike,
    *,
    time_s: float = 0.0,
    mu_m3ps2: float,
    include_j2: bool = False,
    spherical_harmonics: SphericalHarmonics | None = None,
    central_body_radius_m: float = 6_378_136.3,
    j2_coefficient: float = 1.08262668e-3,
    third_body_tables: Sequence[ThirdBodyTable] = (),
) -> NDArray[np.float64]:
    """Evaluate the full configured acceleration numerically.

    This is the numeric counterpart of :func:`_gravity_acceleration`.  It is
    used when converting solved coupled chief/deputy histories to the
    instantaneous RIC frame, where the chief acceleration determines the
    frame's cross-track angular rate.
    """
    position = np.asarray(position_m, dtype=float).reshape(3)
    radius = float(np.linalg.norm(position))
    if radius <= 0.0:
        raise ValueError("position_m must have non-zero norm")
    if spherical_harmonics is not None:
        mu_m3ps2 = spherical_harmonics.resolve_mu(mu_m3ps2)
    acceleration = -float(mu_m3ps2) * position / radius**3
    if include_j2 and spherical_harmonics is not None:
        raise ValueError("Choose spherical_harmonics or J2, not both")
    if include_j2:
        acceleration = acceleration + np.asarray(
            j2_acceleration_components(
                position,
                mu_m3ps2=float(mu_m3ps2),
                radius_m=float(central_body_radius_m),
                j2=float(j2_coefficient),
            ),
            dtype=float,
        )
    if spherical_harmonics is not None:
        acceleration += spherical_harmonics.acceleration(position, mu_m3ps2=mu_m3ps2, time_s=time_s)
    for body in third_body_tables:
        acceleration = acceleration + np.asarray(
            third_body_acceleration_components(
                position,
                body.position_at(float(time_s)),
                mu_m3ps2=float(body.mu_m3ps2),
            ),
            dtype=float,
        )
    return np.asarray(acceleration, dtype=float)


def _gravity_acceleration(
    position_vec,
    *,
    mu_m3ps2: float,
    include_j2: bool = False,
    spherical_harmonics: SphericalHarmonics | None = None,
    central_body_radius_m: float = 6_378_136.3,
    j2_coefficient: float = 1.08262668e-3,
    time_var=None,
    third_body_tables: Sequence[ThirdBodyTable] = (),
):
    """Compose central gravity and requested perturbation accelerations.

    ``time_var`` is needed only when third-body tables are supplied; it is used
    to query each body's interpolated Earth-centered position at the current
    mission-relative phase time.
    """
    if spherical_harmonics is not None:
        mu_m3ps2 = spherical_harmonics.resolve_mu(mu_m3ps2)
    acceleration = _point_mass_acceleration(position_vec, mu_m3ps2)
    if include_j2 and spherical_harmonics is not None:
        raise ValueError("Choose spherical_harmonics or J2, not both")
    if include_j2:
        acceleration = acceleration + _j2_acceleration(
            position_vec,
            mu_m3ps2=mu_m3ps2,
            radius_m=central_body_radius_m,
            j2=j2_coefficient,
        )
    if spherical_harmonics is not None:
        acceleration = acceleration + spherical_harmonics.asset_acceleration(
            position_vec, time_var, mu_m3ps2=mu_m3ps2
        )
    if third_body_tables:
        if time_var is None:
            raise ValueError("Third-body dynamics require an ASSET time variable.")
        for body in third_body_tables:
            body_position = body.position_table(time_var)
            acceleration = acceleration + _third_body_acceleration(
                position_vec,
                body_position,
                mu_m3ps2=float(body.mu_m3ps2),
            )
    return acceleration
