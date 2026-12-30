"""Build linear and nonlinear chief/deputy dynamics."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..astro.kepler import cartesian_to_classic
from ..coordinates import (
    CLASSICAL_RELATIVE_ELEMENTS,
    COUPLED_RELATIVE_ECI,
    COUPLED_RELATIVE_RIC,
    DAMICO_RELATIVE_ELEMENTS,
    RELATIVE_CARTESIAN,
    SolverScaling,
    StateLayout,
)
from ..models import Dynamics, Perturbations
from ..phase import Phase
from ..relative import NonlinearRelative, RelativePropagationMode
from ..relative.dynamics import (
    ClohessyWiltshireODE,
    CoupledRelativeMassCoastODE,
    CoupledRelativeODE,
    CoupledRelativeRICODE,
    FiniteThrustRelativeODE,
    NonlinearRelativeRICODE,
    RelativeOrbitalElementsODE,
)
from ..spacecraft import Spacecraft
from .base import DynamicsContext, DynamicsModel
from .controls import RELATIVE_THRUST
from .environment import force_options, phase_perturbations
from .formulations import cwh_model, nonlinear_relative_model
from .propulsion import first_thruster, is_powered_phase, thrust_control_for_phase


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
        if relative_model.propagation_mode is RelativePropagationMode.COUPLED_ECI:
            powered = is_powered_phase(phase)
            if powered or context.carries_mass:
                return RELATIVE_THRUST.for_control(thrust_control_for_phase(phase), powered=powered)
        layouts = {
            RelativePropagationMode.COUPLED_ECI: COUPLED_RELATIVE_ECI,
            RelativePropagationMode.COUPLED_RIC: COUPLED_RELATIVE_RIC,
            RelativePropagationMode.NONLINEAR_RIC: RELATIVE_CARTESIAN,
            RelativePropagationMode.DAMICO: DAMICO_RELATIVE_ELEMENTS,
            RelativePropagationMode.CLASSICAL_ELEMENTS: CLASSICAL_RELATIVE_ELEMENTS,
        }
        return layouts[relative_model.propagation_mode]

    def asset_units(
        self, context: DynamicsContext, layout: StateLayout, scaling: SolverScaling
    ) -> dict[str, float]:
        """Absolute states scale with the chief orbit, relative states with the mission."""
        if layout.has_state_group("relative_elements"):
            return {"ROE": 1.0, "t": scaling.time_s}
        if not layout.has_state_group("chief_position"):
            return super().asset_units(context, layout, scaling)
        chief = nonlinear_relative_model(context.phase).chief_initial_state_eci
        length = float(np.linalg.norm(chief.r_m))
        velocity = float(np.linalg.norm(chief.v_mps))
        units = {"ChiefR": length, "ChiefV": velocity}
        if layout.has_state_group("deputy_position"):
            units.update(DeputyR=length, DeputyV=velocity, t=scaling.time_s)
            if layout.has_state_group("mass"):
                units["M"] = scaling.mass_kg
        else:
            units.update(super().asset_units(context, layout, scaling))
        return units

    def build_ode(self, context: DynamicsContext):
        phase = context.phase
        model = nonlinear_relative_model(phase)
        if model.propagation_mode is RelativePropagationMode.COUPLED_ECI:
            return _coupled_eci(
                phase,
                model,
                phase_perturbations(phase),
                force_options(context),
                context.carries_mass,
            )
        return _two_body_relative(phase, model, phase.dynamics)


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
