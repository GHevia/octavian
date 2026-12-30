"""Resolve propulsion and validate continuity through a powered phase chain."""

from __future__ import annotations

from collections.abc import Sequence

from ..control import ThrustControl
from ..phase import Phase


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
