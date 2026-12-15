"""Jacobi constant targets for the circular restricted three-body problem."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np

from .base import (
    Constraint,
    ConstraintApplicationContext,
    ConstraintReportContext,
    Where,
    _finite_float,
    _normalize_where,
    _optional_nonnegative_float,
)
from .reporting import _report_row, _values_at_location


@dataclass(frozen=True, slots=True)
class JacobiConstant(Constraint):
    """Constrain the Jacobi integral of a CR3BP phase.

    The compiler evaluates the invariant directly from the phase's synodic
    Cartesian state. Canonical targets are convenient for comparison with
    CR3BP literature; dimensional targets use square meters per square second.

    Args:
        target: Desired Jacobi constant.
        where: ``"Front"``, ``"Back"``, or ``"Path"``.
        tolerance: Optional symmetric non-negative tolerance in the selected
            unit system. Omitting it creates an equality.
        dimensional: Interpret ``target`` and ``tolerance`` as ``m²/s²`` when
            true or canonical CR3BP units when false.
    """

    kind: ClassVar[str] = "jacobi_constant"
    family: ClassVar[str] = "cr3bp_invariant"

    target: float = 0.0
    where: Where = "Front"
    tolerance: float | None = None
    dimensional: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "target", _finite_float("target", self.target))
        object.__setattr__(self, "where", _normalize_where(self.where))
        object.__setattr__(
            self,
            "tolerance",
            _optional_nonnegative_float("tolerance", self.tolerance),
        )
        object.__setattr__(self, "dimensional", bool(self.dimensional))

    @property
    def value(self) -> dict[str, float | bool | None]:
        """Return the target, tolerance, and selected unit system."""
        return {
            "target": self.target,
            "tolerance": self.tolerance,
            "dimensional": self.dimensional,
        }

    def apply(self, phase: Any, context: ConstraintApplicationContext) -> None:
        """Apply the CR3BP Jacobi integral in canonical solver units."""
        system = context.cr3bp_system
        if system is None:
            raise ValueError("Jacobi-constant constraints require Dynamics.cr3bp().")
        vf = context.vector_functions
        arguments = vf.Arguments(6)
        phase_position, phase_velocity = arguments.tolist([(0, 3), (3, 3)])
        if context.cr3bp_dimensional:
            position = phase_position / float(system.separation_m)
            velocity = phase_velocity / float(system.velocity_scale_mps)
        else:
            position = phase_position
            velocity = phase_velocity
        mass_parameter = float(system.mass_parameter)
        x = position[0]
        y = position[1]
        z = position[2]
        primary_displacement = vf.stack([x + mass_parameter, y, z])
        secondary_displacement = vf.stack([x - 1.0 + mass_parameter, y, z])
        potential_twice = (
            x**2
            + y**2
            + 2.0 * (1.0 - mass_parameter) / primary_displacement.norm()
            + 2.0 * mass_parameter / secondary_displacement.norm()
        )
        jacobi = potential_twice - velocity.dot(velocity)
        unit_scale = float(system.velocity_scale_mps**2) if self.dimensional else 1.0
        target = self.target / unit_scale
        tolerance = self.tolerance / unit_scale if self.tolerance is not None else None
        if tolerance is None:
            phase.addEqualCon(
                self.where,
                vf.stack([jacobi - target]),
                range(0, 6),
            )
            return
        phase.addInequalCon(
            self.where,
            vf.stack([jacobi - (target + tolerance)]),
            range(0, 6),
        )
        phase.addInequalCon(
            self.where,
            vf.stack([(target - tolerance) - jacobi]),
            range(0, 6),
        )

    def report(self, context: ConstraintReportContext) -> list[dict[str, Any]]:
        """Report the worst solved Jacobi target error at the selected location."""
        system = context.cr3bp_system
        if system is None:
            return []
        from ..cislunar import jacobi_constant as evaluate_jacobi_constant

        values = np.asarray(
            [
                evaluate_jacobi_constant(
                    row[0:6],
                    system=system,
                    dimensional=context.cr3bp_dimensional,
                )
                for row in np.asarray(context.phase_trajectory, dtype=float)
            ],
            dtype=float,
        )
        if self.dimensional and not context.cr3bp_dimensional:
            values *= float(system.velocity_scale_mps**2)
        elif not self.dimensional and context.cr3bp_dimensional:
            values /= float(system.velocity_scale_mps**2)
        selected = _values_at_location(values, self.where)
        errors = np.abs(selected - self.target)
        actual = float(selected[int(np.argmax(errors))])
        error = actual - self.target
        tolerance = float(self.tolerance or 0.0)
        numerical_tolerance = tolerance + max(
            1.0e-10,
            1.0e-7 * max(1.0, abs(self.target)),
        )
        return [
            _report_row(
                self,
                context,
                name=self.kind,
                target=self.target,
                actual=actual,
                error=error,
                tolerance=tolerance,
                satisfied=abs(error) <= numerical_tolerance,
            )
        ]


def jacobi_constant(
    target: float,
    *,
    where: str = "Front",
    tolerance: float | None = None,
    dimensional: bool = True,
) -> JacobiConstant:
    """Create a direct Jacobi-constant constraint for a CR3BP phase.

    Args:
        target: Desired Jacobi constant.
        where: ``"Front"``, ``"Back"``, or ``"Path"``.
        tolerance: Optional symmetric non-negative tolerance.
        dimensional: Interpret the target and tolerance as ``m²/s²`` when
            true. Set false for the canonical values normally published with
            nondimensional CR3BP states.

    Returns:
        A declarative CR3BP invariant constraint.
    """
    return JacobiConstant(
        target=target,
        where=where,
        tolerance=tolerance,
        dimensional=dimensional,
    )
