"""Shared sampling and diagnostic rows for solved constraints."""

from __future__ import annotations

import numpy as np

from .base import Constraint, ConstraintReportContext


def _values_at_location(values: np.ndarray, where: str) -> np.ndarray:
    """Select front, back, or all path values."""
    if where == "Front":
        return values[0:1]
    if where == "Back":
        return values[-1:]
    return values


def _report_row(
    constraint: Constraint,
    context: ConstraintReportContext,
    *,
    name: str,
    target: float,
    actual: float,
    error: float,
    tolerance: float,
    satisfied: bool,
) -> dict[str, float | str | bool]:
    """Build one standard solved-constraint report row."""
    return {
        "phase": context.phase_name,
        "where": constraint.where,
        "family": constraint.family,
        "constraint": name,
        "target": float(target),
        "tolerance": float(tolerance),
        "actual": float(actual),
        "error": float(error),
        "satisfied": bool(satisfied),
    }


def _scalar_report_row(
    constraint: Constraint,
    context: ConstraintReportContext,
    *,
    name: str,
    target: float,
    tolerance: float | None,
    values: np.ndarray,
) -> dict[str, float | str | bool]:
    """Report the worst solved error for one scalar target."""
    declared_tolerance = 0.0 if tolerance is None else float(tolerance)
    errors = np.asarray(values, dtype=float) - float(target)
    worst_index = int(np.argmax(np.abs(errors)))
    actual = float(np.asarray(values, dtype=float)[worst_index])
    error = float(errors[worst_index])
    numerical_tolerance = max(
        declared_tolerance,
        1.0e-9 * max(1.0, abs(float(target))),
    )
    return _report_row(
        constraint,
        context,
        name=name,
        target=target,
        actual=actual,
        error=error,
        tolerance=declared_tolerance,
        satisfied=abs(error) <= numerical_tolerance,
    )
