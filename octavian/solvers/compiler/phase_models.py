"""Interpret phase declarations and select the native state and control layout."""

from __future__ import annotations

from collections.abc import Sequence

from ...cislunar import CR3BPSystem
from ...control import ThrustControl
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
from ...events import normalize_boundary
from ...phase import Phase
from ...relative import (
    ClohessyWiltshire,
    NonlinearRelative,
    RelativePropagationMode,
)
from ...variables import ImpulsiveDeltaV


def has_impulsive_variable(phase: Phase, where: str) -> bool:
    """Return whether a phase declares an impulsive delta-v at a boundary."""
    location = normalize_boundary(where)
    for variable in phase.variables:
        if isinstance(variable, ImpulsiveDeltaV) and variable.where == location:
            return True
    return phase.has_impulse(location)


def is_chemical_burn(phase: Phase) -> bool:
    """Return whether a phase uses finite chemical-burn dynamics."""
    return powered_phase_kind(phase) == "chemical_burn"


def powered_phase_kind(phase: Phase) -> str | None:
    """Return the normalized propulsion kind for a finite-thrust phase."""
    normalized_mode = (phase.mode or "").strip().lower().replace("-", "_")
    if normalized_mode in ("burn", "chemical_burn", "finite_burn"):
        return "chemical_burn"
    if normalized_mode in ("powered", "finite_thrust"):
        return "finite_thrust"
    if normalized_mode == "low_thrust":
        return "low_thrust"
    return None


def is_powered_phase(phase: Phase) -> bool:
    """Return whether a phase uses the finite-thrust state and control model."""
    return powered_phase_kind(phase) is not None


def thrust_control_for_phase(phase: Phase) -> ThrustControl:
    """Return a phase's explicit control representation or legacy default."""
    return phase.thrust_control or ThrustControl.vector()


def is_coast_like(phase: Phase) -> bool:
    """Return whether a phase uses coast-like translational dynamics."""
    normalized_mode = (phase.mode or "").strip().lower().replace("-", "_")
    return normalized_mode in ("coast", "transfer", "rendezvous", "relative_coast", "cwh")


def cwh_model(phase: Phase) -> ClohessyWiltshire | None:
    """Return the phase's CWH model, when configured."""
    dynamics = phase.dynamics
    model = dynamics.model if dynamics is not None else None
    return model if isinstance(model, ClohessyWiltshire) else None


def nonlinear_relative_model(phase: Phase) -> NonlinearRelative | None:
    """Return the phase's full nonlinear relative model, when configured."""
    dynamics = phase.dynamics
    model = dynamics.model if dynamics is not None else None
    return model if isinstance(model, NonlinearRelative) else None


def is_relative_phase(phase: Phase) -> bool:
    """Return whether a phase uses either full relative dynamics or CWH."""
    return cwh_model(phase) is not None or nonlinear_relative_model(phase) is not None


def cr3bp_model(phase: Phase) -> CR3BPSystem | None:
    """Return a phase's CR3BP system, when configured."""
    dynamics = phase.dynamics
    model = dynamics.model if dynamics is not None else None
    return model if isinstance(model, CR3BPSystem) else None


def cr3bp_is_dimensional(phase: Phase) -> bool:
    """Return whether a CR3BP phase uses SI rather than canonical variables."""
    dynamics = phase.dynamics
    return bool(dynamics.cr3bp_dimensional) if dynamics is not None else True


def mass_state_phase_indices(phases: Sequence[Phase]) -> set[int]:
    """Return phases that carry mass across a continuous powered chain."""
    powered_indices = [idx for idx, phase in enumerate(phases) if is_powered_phase(phase)]
    if not powered_indices:
        return set()

    first_powered = powered_indices[0]
    last_powered = powered_indices[-1]
    return set(range(first_powered, last_powered + 1))


def validate_powered_phase_chain(phases: Sequence[Phase]) -> None:
    """Validate spacecraft and phase continuity for finite-thrust phases.

    Powered phases may appear alone or in any coast/powered sequence. Coast
    phases between the first and last powered phases carry mass so continuity
    links preserve propellant depletion across the chain.
    """
    powered_indices = [idx for idx, phase in enumerate(phases) if is_powered_phase(phase)]
    if not powered_indices:
        return

    reference_spacecraft = None
    chain_controls: list[ThrustControl] = []
    for idx in range(powered_indices[0], powered_indices[-1] + 1):
        phase = phases[idx]
        chain_controls.append(thrust_control_for_phase(phase))
        if not (is_powered_phase(phase) or is_coast_like(phase)):
            raise ValueError(
                "Phases between powered phases must use powered or coast-like dynamics; "
                f"phase {phase.name!r} has mode={phase.mode!r}."
            )
        spacecraft = phase.spacecraft
        if isinstance(spacecraft, str) or spacecraft is None:
            raise ValueError(f"Mass-carrying phase {phase.name!r} requires a Spacecraft object.")
        if reference_spacecraft is None:
            reference_spacecraft = spacecraft
        elif spacecraft != reference_spacecraft:
            raise ValueError(
                "A powered phase chain must use one Spacecraft configuration so mass continuity "
                f"is unambiguous; phase {phase.name!r} uses {spacecraft.name!r}."
            )
        if is_powered_phase(phase):
            thruster = first_thruster(phase)
            if float(thruster.thrust_N) <= 0.0 or float(thruster.isp_s) <= 0.0:
                raise ValueError(
                    f"Powered phase {phase.name!r} requires thrust_N > 0 and isp_s > 0."
                )
    attitude_controls = [control for control in chain_controls if control.carries_attitude]
    if attitude_controls:
        if len(attitude_controls) != len(chain_controls):
            raise ValueError(
                "Euler attitude continuity requires every burn and intermediate "
                "coast in the powered chain to use ThrustControl.euler(...)."
            )
        frames = {control.frame for control in attitude_controls}
        if len(frames) != 1:
            raise ValueError("Linked Euler attitude phases must use one reference frame")


def validate_chemical_burn_transfer(phases: Sequence[Phase]) -> None:
    """Compatibility alias for :func:`validate_powered_phase_chain`."""
    validate_powered_phase_chain(phases)


def first_thruster(phase: Phase):
    """Return the configured thruster for a powered phase."""
    spacecraft = phase.spacecraft
    if isinstance(spacecraft, str) or spacecraft is None:
        raise ValueError(f"Powered phase {phase.name!r} requires a Spacecraft object.")
    thruster_name = str(phase.info.get("thruster", "main"))
    thruster = spacecraft.get_thruster(thruster_name)
    if thruster is not None:
        return thruster
    if len(spacecraft.thrusters) == 1:
        return spacecraft.thrusters[0]
    raise KeyError(f"No thruster named {thruster_name!r} on spacecraft {spacecraft.name!r}")


def phase_dimensions(phase: Phase) -> tuple[int, int, bool]:
    """Return user-visible state and control dimensions for a phase."""
    layout = layout_for_phase(phase)
    return layout.state_dim, layout.control_dim, is_powered_phase(phase)


def layout_for_phase(phase: Phase, *, carries_mass: bool = False) -> StateLayout:
    """Return the named state/control layout required by a phase."""
    if cr3bp_model(phase) is not None:
        return CARTESIAN
    if cwh_model(phase) is not None:
        return RELATIVE_CARTESIAN
    relative_model = nonlinear_relative_model(phase)
    control = thrust_control_for_phase(phase)
    if relative_model is not None:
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
    if is_powered_phase(phase):
        if control.representation == "fixed":
            return CARTESIAN_MASS_FIXED_THRUST
        if control.representation == "euler":
            return CARTESIAN_MASS_EULER_THRUST
        return CARTESIAN_MASS_THRUST
    if carries_mass:
        if control.representation == "euler":
            return CARTESIAN_MASS_EULER_COAST
        return CARTESIAN_MASS
    return CARTESIAN


def compile_phase_dimensions(
    phase: Phase,
    *,
    carries_mass: bool = False,
) -> tuple[int, int, bool]:
    """Return the state/control dimensions required by the compiled ODE."""
    layout = layout_for_phase(phase, carries_mass=carries_mass)
    return layout.state_dim, layout.control_dim, is_powered_phase(phase)
