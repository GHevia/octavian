"""Select a model for a declaration, or inspect it outside a solve."""

from __future__ import annotations

from collections.abc import Sequence

from ..coordinates import StateLayout
from ..phase import Phase
from .base import DynamicsContext, DynamicsModel
from .cr3bp import CR3BPDynamics
from .forces import ThirdBodyTable
from .formulations import cr3bp_model, cwh_model, nonlinear_relative_model
from .inertial import CartesianDynamics
from .propulsion import is_powered_phase
from .relative import CWHDynamics, RelativeDynamics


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


def phase_dimensions(phase: Phase) -> tuple[int, int, bool]:
    """Return user-visible state and control dimensions for a phase."""
    layout = layout_for_phase(phase)
    return layout.state_dim, layout.control_dim, is_powered_phase(phase)
