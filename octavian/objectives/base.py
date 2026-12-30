"""Contract for a cost that can contribute terms anywhere in a mission."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..coordinates import SolverScaling

if TYPE_CHECKING:
    from ..dynamics import ThirdBodyTable
    from ..solvers.compiler.phase_compiler import CompiledPhase


@dataclass(frozen=True, slots=True)
class ObjectiveContext:
    """Compiled phases and units available only while applying a cost."""

    phases: Sequence[CompiledPhase]
    scaling: SolverScaling
    third_body_tables: dict[str, ThirdBodyTable]


@dataclass(frozen=True, slots=True)
class Objective:
    """A mission cost. Subclasses implement apply and choose a unique kind."""

    kind: str
    weight: float = 1.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.weight) or self.weight < 0.0:
            raise ValueError("Objective weight must be finite and non-negative.")

    def apply(self, problem: Any, context: ObjectiveContext) -> None:
        """Add the weighted cost to ASSET, using the supplied phase layouts."""
        raise NotImplementedError(f"Unsupported objective {self.kind!r}")
