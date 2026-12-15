"""Build ASSET equations of motion from a phase and its sampled environment."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from ...astro.kepler import cartesian_to_classic
from ...cislunar import CR3BPODE
from ...dynamics import (
    FiniteThrustECI,
    MassCoastECI,
    PerturbedECI,
    ThirdBodyTable,
    TwoBodyECI,
)
from ...forces import EARTH_EXPONENTIAL_ATMOSPHERE
from ...models import Dynamics, Perturbations
from ...phase import Phase
from ...relative import (
    NonlinearRelative,
    RelativePropagationMode,
)
from ...relative.dynamics import (
    ClohessyWiltshireODE,
    CoupledRelativeMassCoastODE,
    CoupledRelativeODE,
    CoupledRelativeRICODE,
    FiniteThrustRelativeODE,
    NonlinearRelativeRICODE,
    RelativeOrbitalElementsODE,
)
from ...spacecraft import Spacecraft
from ..third_bodies import (
    central_body_name,
    phase_perturbations,
)
from .phase_models import (
    cr3bp_is_dimensional,
    cr3bp_model,
    cwh_model,
    first_thruster,
    is_powered_phase,
    nonlinear_relative_model,
    thrust_control_for_phase,
)


def ode_for_phase(
    phase: Phase,
    *,
    carries_mass: bool = False,
    third_body_tables: Sequence[ThirdBodyTable] = (),
    sun_table: ThirdBodyTable | None = None,
):
    """Construct the ASSET ODE selected by phase intent and environment."""
    dynamics = phase.dynamics
    if dynamics is None:
        raise ValueError(f"Phase {phase.name!r} is missing dynamics.")

    perturbations = phase_perturbations(phase)
    perturbed = dynamics.has_perturbations() or bool(third_body_tables)
    powered = is_powered_phase(phase)
    three_body_model = cr3bp_model(phase)
    if three_body_model is not None:
        if powered or carries_mass:
            raise ValueError("CR3BP phases currently support ballistic coast dynamics only")
        if perturbed:
            raise ValueError("CR3BP phases cannot include additional perturbations")
        return CR3BPODE(system=three_body_model, dimensional=cr3bp_is_dimensional(phase))

    cwh = cwh_model(phase)
    if cwh is not None:
        if powered or carries_mass:
            raise ValueError("CWH phases do not yet support finite-thrust or mass states.")
        if perturbed:
            raise ValueError(
                "Dynamics.cwh is an unforced linear model and cannot include "
                "perturbations. Use Dynamics.relative(...) for exact nonlinear "
                "chief/deputy propagation with perturbations."
            )
        return ClohessyWiltshireODE(mean_motion_radps=cwh.mean_motion_radps)

    relative = nonlinear_relative_model(phase)
    if (
        relative is not None
        and relative.propagation_mode is not RelativePropagationMode.COUPLED_ECI
    ):
        return _two_body_relative(phase, relative, dynamics, perturbed, carries_mass)

    if relative is None and not (powered or carries_mass or perturbed):
        return TwoBodyECI(mu_m3ps2=float(dynamics.mu_m3ps2))

    # All remaining models use the same gravity and spacecraft force arguments.
    force_options = {
        "mu_m3ps2": float(dynamics.mu_m3ps2),
        "j2": bool(perturbations.j2),
        "spherical_harmonics": perturbations.spherical_harmonics,
        "central_body_radius_m": float(dynamics.central_body_radius_m),
        "j2_coefficient": float(dynamics.j2_coefficient),
        "third_body_tables": tuple(third_body_tables),
        **_cannonball_force_options(phase, sun_table=sun_table),
    }

    if relative is not None:
        return _coupled_eci(phase, relative, perturbations, force_options, carries_mass)
    return _inertial(phase, force_options, carries_mass)


def _two_body_relative(
    phase: Phase,
    nonlinear_model: NonlinearRelative,
    dynamics: Dynamics,
    perturbed: bool,
    carries_mass: bool,
):
    """Native RIC and element equations support unforced relative motion."""
    mode = nonlinear_model.propagation_mode
    if perturbed:
        raise ValueError(
            f"Relative propagation mode {mode.value!r} is a two-body "
            "formulation and cannot include perturbations. Use "
            "propagation_mode='coupled_eci' for perturbations."
        )

    if is_powered_phase(phase) or carries_mass:
        raise ValueError(
            "Relative finite-thrust and mass-carrying coast phases require "
            "propagation_mode='coupled_eci'. Native RIC and relative-element "
            "thrust formulations are not implemented yet."
        )
    if not isinstance(phase.spacecraft, Spacecraft):
        raise ValueError(f"Relative phase {phase.name!r} requires a Spacecraft object.")
    if mode is RelativePropagationMode.COUPLED_RIC:
        return CoupledRelativeRICODE(
            mu_m3ps2=float(dynamics.mu_m3ps2),
        )
    if mode is RelativePropagationMode.NONLINEAR_RIC:
        return NonlinearRelativeRICODE(
            mu_m3ps2=float(dynamics.mu_m3ps2),
            chief_orbit_radius_m=float(np.linalg.norm(nonlinear_model.chief_initial_state_eci.r_m)),
        )
    chief_elements = cartesian_to_classic(
        r_m=nonlinear_model.chief_initial_state_eci.r_m,
        v_mps=nonlinear_model.chief_initial_state_eci.v_mps,
        mu_m3ps2=float(dynamics.mu_m3ps2),
    )
    return RelativeOrbitalElementsODE(
        mu_m3ps2=float(dynamics.mu_m3ps2),
        chief_semi_major_axis_m=float(chief_elements["a_m"]),
        representation=mode.value,
    )


def _coupled_eci(
    phase: Phase,
    nonlinear_model: NonlinearRelative,
    perturbations: Perturbations,
    force_options: dict[str, Any],
    carries_mass: bool,
):
    """Configure chief and deputy masses and their separate cannonball properties."""
    deputy = phase.spacecraft
    if not isinstance(deputy, Spacecraft):
        raise ValueError(f"Relative phase {phase.name!r} requires a Spacecraft object.")
    chief = nonlinear_model.chief_spacecraft
    chief_uses_cannonball_force = chief is not None and (
        (perturbations.drag and chief.cannonball.drag_area_m2 > 0.0)
        or (perturbations.srp and chief.cannonball.srp_area_m2 > 0.0)
    )
    if chief_uses_cannonball_force and chief.initial_mass_kg <= 0.0:
        raise ValueError(f"Chief spacecraft {chief.name!r} requires positive mass for drag or SRP.")
    force_options.update(
        {
            "chief_mass_kg": (float(chief.initial_mass_kg) if chief is not None else 1.0),
            "chief_cannonball": (chief.cannonball if chief is not None else None),
            "deputy_cannonball": deputy.cannonball,
        }
    )
    if is_powered_phase(phase):
        thruster = first_thruster(phase)
        return FiniteThrustRelativeODE(
            thrust_N=float(thruster.thrust_N),
            isp_s=float(thruster.isp_s),
            thrust_control=thrust_control_for_phase(phase),
            **force_options,
        )
    if carries_mass:
        return CoupledRelativeMassCoastODE(
            thrust_control=thrust_control_for_phase(phase),
            **force_options,
        )
    return CoupledRelativeODE(
        deputy_mass_kg=float(deputy.initial_mass_kg),
        **force_options,
    )


def _inertial(phase: Phase, force_options: dict[str, Any], carries_mass: bool):
    """Choose powered, mass-carrying or perturbed Cartesian equations."""
    spacecraft = phase.spacecraft
    if not isinstance(spacecraft, Spacecraft):
        raise ValueError(f"Phase {phase.name!r} requires a Spacecraft object.")
    if is_powered_phase(phase):
        thruster = first_thruster(phase)
        return FiniteThrustECI(
            thrust_N=float(thruster.thrust_N),
            isp_s=float(thruster.isp_s),
            thrust_control=thrust_control_for_phase(phase),
            cannonball=spacecraft.cannonball,
            **force_options,
        )
    if carries_mass:
        return MassCoastECI(
            thrust_control=thrust_control_for_phase(phase),
            cannonball=spacecraft.cannonball,
            **force_options,
        )
    return PerturbedECI(
        spacecraft_mass_kg=float(spacecraft.initial_mass_kg),
        cannonball=spacecraft.cannonball,
        **force_options,
    )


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
