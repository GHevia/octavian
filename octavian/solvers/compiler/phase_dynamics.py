"""Build ASSET equations of motion from a phase and its sampled environment."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from ...astro.kepler import cartesian_to_classic
from ...cislunar import CR3BPODE
from ...coordinates import (
    CARTESIAN,
    CARTESIAN_MASS,
    CARTESIAN_MASS_EULER_COAST,
    CARTESIAN_MASS_EULER_THRUST,
    CARTESIAN_MASS_FIXED_THRUST,
    CARTESIAN_MASS_THRUST,
    CLASSICAL_RELATIVE_ELEMENTS,
    COUPLED_RELATIVE_ECI,
    COUPLED_RELATIVE_ECI_MASS,
    COUPLED_RELATIVE_ECI_MASS_EULER_COAST,
    COUPLED_RELATIVE_ECI_MASS_EULER_THRUST,
    COUPLED_RELATIVE_ECI_MASS_FIXED_THRUST,
    COUPLED_RELATIVE_ECI_MASS_THRUST,
    COUPLED_RELATIVE_RIC,
    DAMICO_RELATIVE_ELEMENTS,
    RELATIVE_CARTESIAN,
    StateLayout,
)
from ...dynamics import (
    DynamicsContext,
    DynamicsModel,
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


def model_for_phase(phase: Phase) -> DynamicsModel:
    """Adapt built-in declarations or use a custom model with the same contract."""
    if phase.dynamics is None:
        raise ValueError(f"Phase {phase.name!r} is missing dynamics.")
    model = phase.dynamics.model
    if model is None:
        return CartesianDynamics()
    if isinstance(model, DynamicsModel):
        return model
    if cr3bp_model(phase) is not None:
        return CR3BPDynamics()
    if cwh_model(phase) is not None:
        return CWHDynamics()
    if nonlinear_relative_model(phase) is not None:
        return RelativeDynamics()
    raise ValueError(f"Unsupported dynamics model {type(model).__name__} on phase {phase.name!r}")


def layout_for_phase(phase: Phase, *, carries_mass: bool = False) -> StateLayout:
    """Inspect a phase without constructing solver objects."""
    return model_for_phase(phase).state_layout(DynamicsContext(phase, carries_mass))


def ode_for_phase(
    phase: Phase,
    *,
    carries_mass: bool = False,
    third_body_tables: Sequence[ThirdBodyTable] = (),
    sun_table: ThirdBodyTable | None = None,
):
    """Construct one standalone ODE for analysis or diagnostics."""
    context = DynamicsContext(phase, carries_mass, tuple(third_body_tables), sun_table)
    model = model_for_phase(phase)
    model.validate(context)
    return model.build_ode(context)


class CartesianDynamics(DynamicsModel):
    """Inertial coast and powered arcs compose the same optional forces."""

    def validate(self, context: DynamicsContext) -> None:
        needs_vehicle = context.carries_mass or is_powered_phase(context.phase) or context.perturbed
        if needs_vehicle and not isinstance(context.phase.spacecraft, Spacecraft):
            raise ValueError(f"Phase {context.phase.name!r} requires a Spacecraft object.")

    def state_layout(self, context: DynamicsContext) -> StateLayout:
        control = thrust_control_for_phase(context.phase)
        if is_powered_phase(context.phase):
            if control.representation == "fixed":
                return CARTESIAN_MASS_FIXED_THRUST
            if control.representation == "euler":
                return CARTESIAN_MASS_EULER_THRUST
            return CARTESIAN_MASS_THRUST
        if context.carries_mass:
            if control.representation == "euler":
                return CARTESIAN_MASS_EULER_COAST
            return CARTESIAN_MASS
        return CARTESIAN

    def build_ode(self, context: DynamicsContext):
        phase = context.phase
        if not (is_powered_phase(phase) or context.carries_mass or context.perturbed):
            return TwoBodyECI(mu_m3ps2=float(phase.dynamics.mu_m3ps2))
        return _inertial(phase, _force_options(context), context.carries_mass)


class CR3BPDynamics(DynamicsModel):
    """Rotating-frame circular restricted three-body dynamics."""

    def validate(self, context: DynamicsContext) -> None:
        if is_powered_phase(context.phase) or context.carries_mass:
            raise ValueError("CR3BP phases currently support ballistic coast dynamics only")
        if context.perturbed:
            raise ValueError("CR3BP phases cannot include additional perturbations")

    def state_layout(self, context: DynamicsContext) -> StateLayout:
        return CARTESIAN

    def build_ode(self, context: DynamicsContext):
        phase = context.phase
        return CR3BPODE(system=cr3bp_model(phase), dimensional=cr3bp_is_dimensional(phase))


class CWHDynamics(DynamicsModel):
    """Unforced linear relative motion about a circular chief."""

    def validate(self, context: DynamicsContext) -> None:
        if is_powered_phase(context.phase) or context.carries_mass:
            raise ValueError("CWH phases do not yet support finite-thrust or mass states.")
        if context.perturbed:
            raise ValueError(
                "Dynamics.cwh is an unforced linear model and cannot include "
                "perturbations. Use Dynamics.relative(...) for exact nonlinear "
                "chief/deputy propagation with perturbations."
            )

    def state_layout(self, context: DynamicsContext) -> StateLayout:
        return RELATIVE_CARTESIAN

    def build_ode(self, context: DynamicsContext):
        return ClohessyWiltshireODE(mean_motion_radps=cwh_model(context.phase).mean_motion_radps)


class RelativeDynamics(DynamicsModel):
    """Relative Cartesian and element formulations for a configured chief."""

    def validate(self, context: DynamicsContext) -> None:
        mode = nonlinear_relative_model(context.phase).propagation_mode
        if mode is RelativePropagationMode.COUPLED_ECI:
            return
        if context.perturbed:
            raise ValueError(
                f"Relative propagation mode {mode.value!r} is a two-body "
                "formulation and cannot include perturbations. Use "
                "propagation_mode='coupled_eci' for perturbations."
            )
        if is_powered_phase(context.phase) or context.carries_mass:
            raise ValueError(
                "Relative finite-thrust and mass-carrying coast phases require "
                "propagation_mode='coupled_eci'. Native RIC and relative-element "
                "thrust formulations are not implemented yet."
            )

    def state_layout(self, context: DynamicsContext) -> StateLayout:
        phase = context.phase
        relative_model = nonlinear_relative_model(phase)
        control = thrust_control_for_phase(phase)
        carries_mass = context.carries_mass
        if relative_model.propagation_mode is RelativePropagationMode.COUPLED_ECI:
            if is_powered_phase(phase):
                if control.representation == "fixed":
                    return COUPLED_RELATIVE_ECI_MASS_FIXED_THRUST
                if control.representation == "euler":
                    return COUPLED_RELATIVE_ECI_MASS_EULER_THRUST
                return COUPLED_RELATIVE_ECI_MASS_THRUST
            if carries_mass:
                if control.representation == "euler":
                    return COUPLED_RELATIVE_ECI_MASS_EULER_COAST
                return COUPLED_RELATIVE_ECI_MASS
        layouts = {
            RelativePropagationMode.COUPLED_ECI: COUPLED_RELATIVE_ECI,
            RelativePropagationMode.COUPLED_RIC: COUPLED_RELATIVE_RIC,
            RelativePropagationMode.NONLINEAR_RIC: RELATIVE_CARTESIAN,
            RelativePropagationMode.DAMICO: DAMICO_RELATIVE_ELEMENTS,
            RelativePropagationMode.CLASSICAL_ELEMENTS: CLASSICAL_RELATIVE_ELEMENTS,
        }
        return layouts[relative_model.propagation_mode]

    def build_ode(self, context: DynamicsContext):
        phase = context.phase
        model = nonlinear_relative_model(phase)
        if model.propagation_mode is RelativePropagationMode.COUPLED_ECI:
            return _coupled_eci(
                phase,
                model,
                phase_perturbations(phase),
                _force_options(context),
                context.carries_mass,
            )
        return _two_body_relative(phase, model, phase.dynamics)


def _force_options(context: DynamicsContext) -> dict[str, Any]:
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


def _two_body_relative(
    phase: Phase,
    nonlinear_model: NonlinearRelative,
    dynamics: Dynamics,
):
    """Native RIC and element equations support unforced relative motion."""
    mode = nonlinear_model.propagation_mode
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
