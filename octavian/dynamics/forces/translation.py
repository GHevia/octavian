"""Combine gravity with atmospheric drag and solar pressure."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ...forces import (
    SOLAR_PRESSURE_AT_1_AU_NPM2,
    Cannonball,
    ExponentialAtmosphere,
    cannonball_drag_acceleration,
    cannonball_srp_acceleration,
)
from ...gravity import SphericalHarmonics
from .cannonball import _cannonball_acceleration
from .gravity import _gravity_acceleration, gravity_acceleration_components
from .third_body import ThirdBodyTable


def translational_acceleration_components(
    position_m: ArrayLike,
    velocity_mps: ArrayLike,
    *,
    time_s: float = 0.0,
    mass_kg: float,
    mu_m3ps2: float,
    include_j2: bool = False,
    spherical_harmonics: SphericalHarmonics | None = None,
    central_body_radius_m: float = 6_378_136.3,
    j2_coefficient: float = 1.08262668e-3,
    third_body_tables: Sequence[ThirdBodyTable] = (),
    include_drag: bool = False,
    include_srp: bool = False,
    cannonball: Cannonball | None = None,
    atmosphere: ExponentialAtmosphere | None = None,
    sun_table: ThirdBodyTable | None = None,
    solar_pressure_at_1au_Npm2: float = SOLAR_PRESSURE_AT_1_AU_NPM2,
) -> NDArray[np.float64]:
    """Evaluate gravity plus optional cannonball drag and SRP numerically.

    This function is the numerical counterpart of the common ASSET force
    expression.  It is used by relative propagation and by RIC conversion,
    where the chief acceleration determines the instantaneous frame rate.

    Args:
        position_m: Central-body inertial position.
        velocity_mps: Central-body inertial velocity.
        time_s: Mission-relative time used by ephemeris tables.
        mass_kg: Instantaneous spacecraft mass.
        mu_m3ps2: Central-body gravitational parameter.
        include_j2: Include central-body J2.
        spherical_harmonics: Optional normalized gravity field, mutually exclusive with J2.
        central_body_radius_m: Central-body radius.
        j2_coefficient: Central-body J2 coefficient.
        third_body_tables: Gravity ephemeris tables.
        include_drag: Include exponential-atmosphere drag.
        include_srp: Include cannonball solar radiation pressure.
        cannonball: Spacecraft area and coefficient properties.
        atmosphere: Required when drag is enabled.
        sun_table: Required when SRP is enabled.
        solar_pressure_at_1au_Npm2: Radiation pressure at one AU.

    Returns:
        Three-component inertial acceleration in m/s².
    """
    position = np.asarray(position_m, dtype=float).reshape(3)
    velocity = np.asarray(velocity_mps, dtype=float).reshape(3)
    acceleration = gravity_acceleration_components(
        position,
        time_s=time_s,
        mu_m3ps2=mu_m3ps2,
        include_j2=include_j2,
        spherical_harmonics=spherical_harmonics,
        central_body_radius_m=central_body_radius_m,
        j2_coefficient=j2_coefficient,
        third_body_tables=third_body_tables,
    )
    properties = cannonball or Cannonball()
    if include_drag and properties.drag_area_m2 > 0.0:
        if atmosphere is None:
            raise ValueError("Drag acceleration requires an atmosphere model")
        acceleration = acceleration + cannonball_drag_acceleration(
            position,
            velocity,
            mass_kg=mass_kg,
            central_body_radius_m=central_body_radius_m,
            cannonball=properties,
            atmosphere=atmosphere,
        )
    if include_srp and properties.srp_area_m2 > 0.0:
        if sun_table is None:
            raise ValueError("SRP acceleration requires a Sun ephemeris table")
        acceleration = acceleration + cannonball_srp_acceleration(
            position,
            sun_table.position_at(float(time_s)),
            mass_kg=mass_kg,
            cannonball=properties,
            solar_pressure_at_1au_Npm2=solar_pressure_at_1au_Npm2,
        )
    return np.asarray(acceleration, dtype=float)


def _translational_acceleration(
    position_vec,
    velocity_vec,
    mass,
    *,
    mu_m3ps2: float,
    include_j2: bool = False,
    spherical_harmonics: SphericalHarmonics | None = None,
    central_body_radius_m: float = 6_378_136.3,
    j2_coefficient: float = 1.08262668e-3,
    time_var=None,
    third_body_tables: Sequence[ThirdBodyTable] = (),
    include_drag: bool = False,
    include_srp: bool = False,
    cannonball: Cannonball | None = None,
    atmosphere: ExponentialAtmosphere | None = None,
    sun_table: ThirdBodyTable | None = None,
    solar_pressure_at_1au_Npm2: float = SOLAR_PRESSURE_AT_1_AU_NPM2,
):
    """Compose the shared gravity, drag, and SRP ASSET acceleration."""
    gravity = _gravity_acceleration(
        position_vec,
        mu_m3ps2=mu_m3ps2,
        include_j2=include_j2,
        spherical_harmonics=spherical_harmonics,
        central_body_radius_m=central_body_radius_m,
        j2_coefficient=j2_coefficient,
        time_var=time_var,
        third_body_tables=third_body_tables,
    )
    return gravity + _cannonball_acceleration(
        position_vec,
        velocity_vec,
        mass,
        central_body_radius_m=central_body_radius_m,
        include_drag=include_drag,
        include_srp=include_srp,
        cannonball=cannonball,
        atmosphere=atmosphere,
        time_var=time_var,
        sun_table=sun_table,
        solar_pressure_at_1au_Npm2=solar_pressure_at_1au_Npm2,
    )
