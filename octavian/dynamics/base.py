"""Contract for translating a physical formulation into an ASSET phase."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..coordinates import EARTH_INERTIAL, CoordinateFrame, SolverScaling, StateLayout

if TYPE_CHECKING:
    from ..phase import Phase
    from .forces import ThirdBodyTable


@dataclass(frozen=True, slots=True)
class DynamicsContext:
    """Per-phase inputs. A model is reusable across solves and owns no ASSET state."""

    phase: Phase
    carries_mass: bool = False
    third_body_tables: tuple[ThirdBodyTable, ...] = ()
    sun_table: ThirdBodyTable | None = None

    @property
    def perturbed(self) -> bool:
        return self.phase.dynamics.has_perturbations() or bool(self.third_body_tables)


class DynamicsModel(ABC):
    """Implement these methods to supply equations through Dynamics(model=...)."""

    frame: CoordinateFrame = EARTH_INERTIAL
    scaling: SolverScaling | None = None

    @abstractmethod
    def validate(self, context: DynamicsContext) -> None:
        """Reject incompatible controls, forces or other phase settings."""

    @abstractmethod
    def state_layout(self, context: DynamicsContext) -> StateLayout:
        """Describe the state and control groups consumed by the ODE."""

    @abstractmethod
    def build_ode(self, context: DynamicsContext) -> Any:
        """Construct a fresh ASSET ODE for this solve."""

    def asset_units(
        self, context: DynamicsContext, layout: StateLayout, scaling: SolverScaling
    ) -> dict[str, float]:
        """Supply ASSET scales for the model's named variables."""
        units = {"R": scaling.length_m, "V": scaling.velocity_mps, "t": scaling.time_s}
        if layout.has_state_group("mass"):
            units["M"] = scaling.mass_kg
        return units
