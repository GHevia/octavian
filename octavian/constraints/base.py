"""Constraint contracts, location validation and common ASSET targets."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import Any, ClassVar, Literal, Protocol

import numpy as np

Where = Literal["Front", "Back", "Path"]
RelativeElementRepresentation = Literal["damico", "classical_elements"]


class ConstraintApplicationContext(Protocol):
    """Compiler-owned data available while a constraint is applied."""

    vector_functions: Any
    layout: Any
    declared_phase: Any
    phase_index: int
    mu_m3ps2: float
    cr3bp_system: Any | None
    cr3bp_dimensional: bool
    is_relative_phase: bool
    relative_expressions: Any | None
    third_body_tables: dict[str, Any]
    solar_direction_table: Any | None
    solar_position_table: Any | None


class ConstraintReportContext(Protocol):
    """Solved phase data available to constraint reporting methods."""

    phase_name: str
    phase_trajectory: np.ndarray
    native_trajectory: np.ndarray
    relative_trajectory: np.ndarray | None
    layout: Any
    mu_m3ps2: float
    cr3bp_system: Any | None
    cr3bp_dimensional: bool
    solar_direction_at: Callable[[np.ndarray], np.ndarray] | None


def _normalize_where(where: str) -> Where:
    """Normalize user spelling variants for constraint locations."""
    normalized = (where or "").strip().lower()
    if normalized in ("front", "start", "initial", "t0"):
        return "Front"
    if normalized in ("back", "end", "final", "tf"):
        return "Back"
    if normalized in ("path", "all", "trajectory"):
        return "Path"
    raise ValueError(f"Unknown where={where!r}. Use 'front', 'back', or 'path'.")


def _finite_float(name: str, value: float) -> float:
    """Validate and return a finite scalar float."""
    scalar = float(value)
    if not np.isfinite(scalar):
        raise ValueError(f"{name} must be finite.")
    return scalar


def _optional_nonnegative_float(name: str, value: float | None) -> float | None:
    """Validate an optional non-negative scalar float."""
    if value is None:
        return None
    scalar = _finite_float(name, value)
    if scalar < 0.0:
        raise ValueError(f"{name} must be >= 0.")
    return scalar


def _apply_expression_target(
    phase: Any,
    context: ConstraintApplicationContext,
    *,
    where: str,
    residual: Any,
    argument_indices: Sequence[int],
    tolerance: float | None,
) -> None:
    """Apply an equality or symmetric tolerance band to a scalar residual."""
    indices = tuple(int(index) for index in argument_indices)
    if tolerance is None:
        phase.addEqualCon(where, residual, indices)
        return
    vf = context.vector_functions
    phase.addInequalCon(where, vf.stack([residual - float(tolerance)]), indices)
    phase.addInequalCon(where, vf.stack([-residual - float(tolerance)]), indices)


def _apply_scalar_target(
    phase: Any,
    context: ConstraintApplicationContext,
    *,
    where: str,
    state_index: int,
    target: float,
    tolerance: float | None,
) -> None:
    """Apply an equality or tolerance band to one native state variable."""
    variable = context.vector_functions.Arguments(1).tolist()[0]
    _apply_expression_target(
        phase,
        context,
        where=where,
        residual=variable - float(target),
        argument_indices=(int(state_index),),
        tolerance=tolerance,
    )


class Constraint(ABC):
    """Abstract base class for all mission constraints.

    Concrete constraints own their ASSET compilation formula in :meth:`apply`.
    The compiler supplies phase-specific data through a transient context.
    """

    kind: ClassVar[str]
    family: ClassVar[str]
    where: Where

    @property
    @abstractmethod
    def value(self) -> Any:
        """Return the canonical constraint payload."""

    @abstractmethod
    def apply(self, phase: Any, context: ConstraintApplicationContext) -> None:
        """Apply this declaration to a compiled solver phase."""

    def report(self, context: ConstraintReportContext) -> list[dict[str, Any]]:
        """Return solved-value report rows when this constraint supports them."""
        del context
        return []
