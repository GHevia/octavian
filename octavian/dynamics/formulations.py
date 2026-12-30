"""Read the configured relative or rotating-frame formulation."""

from __future__ import annotations

from ..cislunar import CR3BPSystem
from ..phase import Phase
from ..relative import ClohessyWiltshire, NonlinearRelative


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
