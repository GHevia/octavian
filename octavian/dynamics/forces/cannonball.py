"""Form ASSET expressions for atmospheric drag and solar pressure."""

from __future__ import annotations

from ..._asset import vf
from ...forces import (
    ASTRONOMICAL_UNIT_M,
    Cannonball,
    ExponentialAtmosphere,
)
from .third_body import ThirdBodyTable


def _cannonball_acceleration(
    position_vec,
    velocity_vec,
    mass,
    *,
    central_body_radius_m: float,
    include_drag: bool,
    include_srp: bool,
    cannonball: Cannonball | None,
    atmosphere: ExponentialAtmosphere | None,
    time_var,
    sun_table: ThirdBodyTable | None,
    solar_pressure_at_1au_Npm2: float,
):
    """Build ASSET expressions for the configured non-gravitational forces."""
    properties = cannonball or Cannonball()
    acceleration = 0.0 * position_vec
    if include_drag and properties.drag_area_m2 > 0.0:
        if atmosphere is None:
            raise ValueError("Drag dynamics require an atmosphere model")
        atmospheric_velocity = vf.stack(
            [
                -atmosphere.rotation_rate_radps * position_vec[1],
                atmosphere.rotation_rate_radps * position_vec[0],
                0.0 * position_vec[2],
            ]
        )
        relative_velocity = velocity_vec - atmospheric_velocity
        altitude = position_vec.norm() - float(central_body_radius_m)
        density = float(atmosphere.reference_density_kgpm3) * vf.exp(
            -(altitude - float(atmosphere.reference_altitude_m)) / float(atmosphere.scale_height_m)
        )
        drag_scale = -0.5 * density * properties.drag_coefficient * properties.drag_area_m2 / mass
        acceleration = acceleration + drag_scale * relative_velocity.norm() * relative_velocity
    if include_srp and properties.srp_area_m2 > 0.0:
        if time_var is None or sun_table is None:
            raise ValueError("SRP dynamics require time and a Sun ephemeris table")
        sun_to_spacecraft = position_vec - sun_table.position_table(time_var)
        distance = sun_to_spacecraft.norm()
        srp_scale = (
            float(solar_pressure_at_1au_Npm2)
            * properties.reflectivity_coefficient
            * properties.srp_area_m2
            / mass
            * (ASTRONOMICAL_UNIT_M / distance) ** 2
        )
        acceleration = acceleration + srp_scale * sun_to_spacecraft.normalized()
    return acceleration
