"""Validate the environment and prepare shared force options for the equations."""

from __future__ import annotations

from typing import Any

from ..forces import EARTH_EXPONENTIAL_ATMOSPHERE
from ..phase import Phase
from ..spacecraft import Spacecraft
from .base import DynamicsContext
from .forces import MOON_MU_M3PS2, SUN_MU_M3PS2, ThirdBodyTable

SUPPORTED_THIRD_BODY_MU_M3PS2 = {
    "moon": MOON_MU_M3PS2,
    "sun": SUN_MU_M3PS2,
}


def central_body_name(dynamics) -> str:
    """Return the physical central body behind inertial or relative metadata."""
    central_body = getattr(dynamics, "central_body", None)
    name = getattr(central_body, "name", central_body)
    if name is None:
        model_body = getattr(getattr(dynamics, "model", None), "central_body", None)
        name = getattr(model_body, "name", model_body)
    if name is None:
        name = getattr(getattr(dynamics, "frame", None), "origin", "")
    return str(name).strip().lower()


def phase_perturbations(phase: Phase):
    """Return supported perturbation flags for a phase.

    This is the composable solver's last validation point before ASSET objects
    are constructed. Unknown third-body names fail here with an explicit error
    rather than deeper in the vector-function build.
    """
    dynamics = getattr(phase, "dynamics", None)
    if dynamics is None:
        raise ValueError(f"Phase {phase.name!r} is missing dynamics.")
    perturbations = dynamics.active_perturbations()
    third_bodies = perturbations.active_third_bodies()
    unsupported_bodies = [
        body for body in third_bodies if body not in SUPPORTED_THIRD_BODY_MU_M3PS2
    ]
    if unsupported_bodies:
        raise NotImplementedError(
            "Composable solver supports Moon and Sun third-body gravity; "
            "unsupported third bodies: "
            f"{', '.join(unsupported_bodies)}."
        )
    if third_bodies and central_body_name(dynamics) != "earth":
        raise ValueError(
            "The bundled Sun/Moon BSP is Earth-centered, so third-body gravity "
            "requires an Earth central body."
        )
    if perturbations.srp and central_body_name(dynamics) != "earth":
        raise ValueError(
            "The bundled Sun BSP is Earth-centered, so SRP currently "
            "requires Earth-centered inertial dynamics."
        )
    return perturbations


def force_options(context: DynamicsContext) -> dict[str, Any]:
    """Use the same force declarations for inertial and coupled relative motion."""
    phase = context.phase
    dynamics = phase.dynamics
    perturbations = phase_perturbations(phase)
    return {
        "mu_m3ps2": float(dynamics.mu_m3ps2),
        "j2": bool(perturbations.j2),
        "spherical_harmonics": perturbations.spherical_harmonics,
        "central_body_radius_m": float(dynamics.central_body_radius_m),
        "j2_coefficient": float(dynamics.j2_coefficient),
        "third_body_tables": context.third_body_tables,
        **_cannonball_force_options(phase, sun_table=context.sun_table),
    }


def _cannonball_force_options(
    phase: Phase,
    *,
    sun_table: ThirdBodyTable | None,
) -> dict[str, Any]:
    """Return validated drag/SRP options for one phase spacecraft."""
    dynamics = phase.dynamics
    if dynamics is None:
        raise ValueError(f"Phase {phase.name!r} is missing dynamics.")
    perturbations = phase_perturbations(phase)
    if not perturbations.drag and not perturbations.srp:
        return {
            "drag": False,
            "srp": False,
            "atmosphere": None,
            "sun_table": None,
            "solar_pressure_at_1au_Npm2": perturbations.solar_pressure_at_1au_Npm2,
        }
    spacecraft = phase.spacecraft
    if not isinstance(spacecraft, Spacecraft):
        raise ValueError(
            f"Phase {phase.name!r} requires a Spacecraft object when drag or SRP is enabled."
        )
    if spacecraft.initial_mass_kg <= 0.0:
        raise ValueError(f"Spacecraft {spacecraft.name!r} requires positive mass for drag or SRP.")
    if perturbations.drag and spacecraft.cannonball.drag_area_m2 <= 0.0:
        raise ValueError(
            f"Spacecraft {spacecraft.name!r} requires cannonball.drag_area_m2 > 0 "
            "when drag is enabled."
        )
    if perturbations.srp and spacecraft.cannonball.srp_area_m2 <= 0.0:
        raise ValueError(
            f"Spacecraft {spacecraft.name!r} requires cannonball.srp_area_m2 > 0 "
            "when SRP is enabled."
        )
    atmosphere = perturbations.atmosphere
    if perturbations.drag and atmosphere is None:
        if central_body_name(dynamics) != "earth":
            raise ValueError("Non-Earth drag dynamics require Perturbations(atmosphere=...).")
        atmosphere = EARTH_EXPONENTIAL_ATMOSPHERE
    if perturbations.srp and sun_table is None:
        raise ValueError("SRP dynamics require a sampled Sun ephemeris table.")
    return {
        "drag": bool(perturbations.drag),
        "srp": bool(perturbations.srp),
        "atmosphere": atmosphere,
        "sun_table": sun_table,
        "solar_pressure_at_1au_Npm2": perturbations.solar_pressure_at_1au_Npm2,
    }
