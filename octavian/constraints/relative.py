"""RIC state and relative orbital element targets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np

from .base import (
    Constraint,
    ConstraintApplicationContext,
    ConstraintReportContext,
    RelativeElementRepresentation,
    Where,
    _apply_scalar_target,
    _finite_float,
    _normalize_where,
    _optional_nonnegative_float,
)
from .reporting import _scalar_report_row, _values_at_location


@dataclass(frozen=True, slots=True)
class RelativeStateComponent(Constraint):
    """Constrain one native RIC position or velocity component.

    Components are ``R``, ``I``, ``C``, ``Rdot``, ``Idot``, and ``Cdot``.
    The target and optional tolerance use meters for position and meters per
    second for velocity. The compiler applies this constraint directly to a
    native RIC formulation; it never reconstructs an absolute deputy state.
    """

    kind: ClassVar[str] = "relative_state_component"
    family: ClassVar[str] = "relative_state"

    component: str = "R"
    target: float = 0.0
    where: Where = "Back"
    tolerance: float | None = None

    def __post_init__(self) -> None:
        aliases = {
            "r": "R",
            "radial": "R",
            "x": "R",
            "i": "I",
            "in_track": "I",
            "intrack": "I",
            "y": "I",
            "c": "C",
            "cross_track": "C",
            "crosstrack": "C",
            "z": "C",
            "rdot": "Rdot",
            "r_dot": "Rdot",
            "xdot": "Rdot",
            "idot": "Idot",
            "i_dot": "Idot",
            "ydot": "Idot",
            "cdot": "Cdot",
            "c_dot": "Cdot",
            "zdot": "Cdot",
        }
        normalized = str(self.component).strip().lower().replace("-", "_").replace(" ", "_")
        if normalized not in aliases:
            raise ValueError("component must be one of R, I, C, Rdot, Idot, or Cdot")
        object.__setattr__(self, "component", aliases[normalized])
        object.__setattr__(self, "target", _finite_float("target", self.target))
        object.__setattr__(self, "where", _normalize_where(self.where))
        object.__setattr__(
            self,
            "tolerance",
            _optional_nonnegative_float("tolerance", self.tolerance),
        )

    @property
    def value(self) -> dict[str, float | str | None]:
        """Return the normalized component target payload."""
        return {
            "component": self.component,
            "target": self.target,
            "tolerance": self.tolerance,
        }

    def apply(self, phase: Any, context: ConstraintApplicationContext) -> None:
        """Apply a scalar target to one native RIC component."""
        groups = {
            "R": ("position", 0),
            "I": ("position", 1),
            "C": ("position", 2),
            "Rdot": ("velocity", 0),
            "Idot": ("velocity", 1),
            "Cdot": ("velocity", 2),
        }
        group, offset = groups[self.component]
        try:
            state_index = context.layout.state_indices(group)[offset]
        except (KeyError, IndexError) as exc:
            raise ValueError(
                "RIC component constraints require CWH, 'nonlinear_ric', or "
                "'coupled_ric' propagation; the selected layout is "
                f"{context.layout.name!r}"
            ) from exc
        _apply_scalar_target(
            phase,
            context,
            where=self.where,
            state_index=state_index,
            target=self.target,
            tolerance=self.tolerance,
        )

    def report(self, context: ConstraintReportContext) -> list[dict[str, Any]]:
        """Report the worst solved error for one RIC component."""
        groups = {
            "R": ("position", 0),
            "I": ("position", 1),
            "C": ("position", 2),
            "Rdot": ("velocity", 0),
            "Idot": ("velocity", 1),
            "Cdot": ("velocity", 2),
        }
        group, offset = groups[self.component]
        index = context.layout.state_indices(group)[offset]
        trajectory = np.asarray(context.native_trajectory, dtype=float)
        return [
            _scalar_report_row(
                self,
                context,
                name=f"ric_{self.component}",
                target=self.target,
                tolerance=self.tolerance,
                values=_values_at_location(trajectory[:, index], self.where),
            )
        ]


@dataclass(frozen=True, slots=True)
class RelativeOrbitalElementConstraint(Constraint):
    """Constrain one native relative orbital element.

    D'Amico names are ``delta_a``, ``delta_lambda``, ``delta_ex``,
    ``delta_ey``, ``delta_ix``, and ``delta_iy``. Classical-difference names
    are ``delta_a_m``, ``delta_e``, ``delta_i``, ``delta_raan``,
    ``delta_argp``, and ``delta_mean_anomaly``. Angles are radians.
    """

    kind: ClassVar[str] = "relative_orbital_element"
    family: ClassVar[str] = "relative_orbital_element"

    element: str = "delta_a"
    target: float = 0.0
    representation: RelativeElementRepresentation | str = "damico"
    where: Where = "Back"
    tolerance: float | None = None

    def __post_init__(self) -> None:
        representation = _normalize_relative_element_representation(self.representation)
        element = _normalize_relative_element_name(
            self.element,
            representation,
        )
        object.__setattr__(self, "representation", representation)
        object.__setattr__(self, "element", element)
        object.__setattr__(self, "target", _finite_float("target", self.target))
        object.__setattr__(self, "where", _normalize_where(self.where))
        object.__setattr__(
            self,
            "tolerance",
            _optional_nonnegative_float("tolerance", self.tolerance),
        )

    @property
    def value(self) -> dict[str, float | str | None]:
        """Return the normalized relative-element target payload."""
        return {
            "representation": self.representation,
            "element": self.element,
            "target": self.target,
            "tolerance": self.tolerance,
        }

    def apply(self, phase: Any, context: ConstraintApplicationContext) -> None:
        """Apply one scalar native relative-orbital-element target."""
        expected_layout = (
            "damico_relative_elements"
            if self.representation == "damico"
            else "classical_relative_elements"
        )
        if context.layout.name != expected_layout:
            raise ValueError(
                f"{self.representation!r} constraints require a matching native "
                "relative-element propagation mode; selected layout is "
                f"{context.layout.name!r}"
            )
        _apply_scalar_target(
            phase,
            context,
            where=self.where,
            state_index=context.layout.state_indices(self.element)[0],
            target=self.target,
            tolerance=self.tolerance,
        )

    def report(self, context: ConstraintReportContext) -> list[dict[str, Any]]:
        """Report the worst solved error for one relative orbital element."""
        trajectory = np.asarray(context.native_trajectory, dtype=float)
        index = context.layout.state_indices(self.element)[0]
        return [
            _scalar_report_row(
                self,
                context,
                name=f"{self.representation}_{self.element}",
                target=self.target,
                tolerance=self.tolerance,
                values=_values_at_location(trajectory[:, index], self.where),
            )
        ]


@dataclass(frozen=True, slots=True)
class RelativeOrbitalElementsConstraint(Constraint):
    """Constrain all six native relative orbital elements at one location."""

    kind: ClassVar[str] = "relative_orbital_elements"
    family: ClassVar[str] = "relative_orbital_element"

    elements: Any = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    representation: RelativeElementRepresentation | str | None = None
    where: Where = "Front"

    def __post_init__(self) -> None:
        inferred_representation = (
            "classical_elements"
            if hasattr(self.elements, "delta_a_m")
            else "damico"
            if hasattr(self.elements, "delta_lambda_rad")
            else None
        )
        representation = _normalize_relative_element_representation(
            self.representation or inferred_representation or "damico"
        )
        if inferred_representation is not None and inferred_representation != representation:
            raise ValueError(
                f"elements object does not match the requested {representation!r} representation"
            )
        source = (
            self.elements.as_vector()  # type: ignore[attr-defined]
            if hasattr(self.elements, "as_vector")
            else self.elements
        )
        elements = np.asarray(source, dtype=float).reshape(6)
        if not np.all(np.isfinite(elements)):
            raise ValueError("elements must contain six finite values")
        object.__setattr__(self, "representation", representation)
        object.__setattr__(self, "elements", elements)
        object.__setattr__(self, "where", _normalize_where(self.where))

    @property
    def value(self) -> dict[str, Any]:
        """Return the normalized six-element target payload."""
        return {
            "representation": self.representation,
            "elements": np.asarray(self.elements, dtype=float),
        }

    def apply(self, phase: Any, context: ConstraintApplicationContext) -> None:
        """Fix all six native relative orbital elements at one location."""
        expected_layout = (
            "damico_relative_elements"
            if self.representation == "damico"
            else "classical_relative_elements"
        )
        if context.layout.name != expected_layout:
            raise ValueError(
                f"{self.representation!r} constraints require a matching native "
                "relative-element propagation mode; selected layout is "
                f"{context.layout.name!r}"
            )
        phase.addBoundaryValue(
            self.where,
            list(context.layout.state_indices("relative_elements")),
            np.asarray(self.elements, dtype=float),
        )

    def report(self, context: ConstraintReportContext) -> list[dict[str, Any]]:
        """Report the worst solved error for each relative orbital element."""
        trajectory = np.asarray(context.native_trajectory, dtype=float)
        indices = context.layout.state_indices("relative_elements")
        names = context.layout.state_names
        return [
            _scalar_report_row(
                self,
                context,
                name=f"{self.representation}_{names[index]}",
                target=float(target),
                tolerance=None,
                values=_values_at_location(trajectory[:, index], self.where),
            )
            for index, target in zip(indices, self.elements, strict=True)
        ]


def _normalize_relative_element_representation(
    representation: RelativeElementRepresentation | str,
) -> RelativeElementRepresentation:
    """Normalize a relative-element representation name."""
    normalized = str(representation).strip().lower().replace("-", "_")
    aliases = {
        "damico": "damico",
        "d_amico": "damico",
        "roe": "damico",
        "classical": "classical_elements",
        "classical_elements": "classical_elements",
    }
    if normalized not in aliases:
        raise ValueError("representation must be 'damico' or 'classical_elements'")
    return aliases[normalized]  # type: ignore[return-value]


def _normalize_relative_element_name(
    element: str,
    representation: RelativeElementRepresentation,
) -> str:
    """Normalize one relative-element name for its representation."""
    normalized = str(element).strip().lower().replace("δ", "delta_").replace("-", "_")
    aliases = {
        "da": "delta_a" if representation == "damico" else "delta_a_m",
        "dlambda": "delta_lambda",
        "dex": "delta_ex",
        "dey": "delta_ey",
        "dix": "delta_ix",
        "diy": "delta_iy",
        "de": "delta_e",
        "di": "delta_i",
        "draan": "delta_raan",
        "dargp": "delta_argp",
        "dm": "delta_mean_anomaly",
    }
    normalized = aliases.get(normalized, normalized)
    valid = (
        {
            "delta_a",
            "delta_lambda",
            "delta_ex",
            "delta_ey",
            "delta_ix",
            "delta_iy",
        }
        if representation == "damico"
        else {
            "delta_a_m",
            "delta_e",
            "delta_i",
            "delta_raan",
            "delta_argp",
            "delta_mean_anomaly",
        }
    )
    if normalized not in valid:
        choices = ", ".join(sorted(valid))
        raise ValueError(f"Unknown {representation} element {element!r}; choose one of {choices}")
    return normalized


def ric_state(
    component: str,
    target: float,
    *,
    where: str = "Back",
    tolerance: float | None = None,
) -> RelativeStateComponent:
    """Create a direct constraint on one native RIC state component.

    Use a native RIC propagation mode (CWH, ``"nonlinear_ric"``, or
    ``"coupled_ric"``) so the optimizer applies the target without converting
    through absolute coordinates.
    """
    return RelativeStateComponent(
        component=component,
        target=target,
        where=where,
        tolerance=tolerance,
    )


def relative_orbital_element(
    element: str,
    target: float,
    *,
    representation: RelativeElementRepresentation | str = "damico",
    where: str = "Back",
    tolerance: float | None = None,
) -> RelativeOrbitalElementConstraint:
    """Create a direct scalar relative-orbital-element constraint."""
    return RelativeOrbitalElementConstraint(
        element=element,
        target=target,
        representation=representation,
        where=where,
        tolerance=tolerance,
    )


def relative_orbital_elements(
    elements: Any,
    *,
    representation: RelativeElementRepresentation | str | None = None,
    where: str = "Front",
) -> RelativeOrbitalElementsConstraint:
    """Create a direct six-element relative-orbit boundary constraint.

    ``elements`` may be a six-value sequence or one of the relative-element
    dataclasses from :mod:`octavian.relative`.
    """
    return RelativeOrbitalElementsConstraint(
        elements=elements,
        representation=representation,
        where=where,
    )
