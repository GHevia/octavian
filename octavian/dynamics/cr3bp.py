"""Adapt a circular restricted three-body system to an ASSET phase."""

from __future__ import annotations

from ..cislunar import CR3BPODE
from ..coordinates import (
    CARTESIAN,
    StateLayout,
)
from .base import DynamicsContext, DynamicsModel
from .formulations import cr3bp_is_dimensional, cr3bp_model
from .propulsion import is_powered_phase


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
