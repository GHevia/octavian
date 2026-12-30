"""Build inertial coast and finite-thrust dynamics."""

from __future__ import annotations

from typing import Any

from ..coordinates import (
    CARTESIAN,
    CARTESIAN_MASS,
    CARTESIAN_MASS_EULER_COAST,
    CARTESIAN_MASS_EULER_THRUST,
    CARTESIAN_MASS_FIXED_THRUST,
    CARTESIAN_MASS_THRUST,
    StateLayout,
)
from ..phase import Phase
from ..spacecraft import Spacecraft
from .base import DynamicsContext, DynamicsModel
from .cartesian import FiniteThrustECI, MassCoastECI, PerturbedECI, TwoBodyECI
from .environment import force_options
from .propulsion import first_thruster, is_powered_phase, thrust_control_for_phase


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
        return _inertial(phase, force_options(context), context.carries_mass)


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
