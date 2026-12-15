"""Cartesian boundary, component and periodic state constraints."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np

from ..specs import BoundaryState
from .base import (
    Constraint,
    ConstraintApplicationContext,
    Where,
    _finite_float,
    _normalize_where,
    _optional_nonnegative_float,
)

_CARTESIAN_COMPONENT_ALIASES = {
    "x": "x",
    "rx": "x",
    "r_x": "x",
    "y": "y",
    "ry": "y",
    "r_y": "y",
    "z": "z",
    "rz": "z",
    "r_z": "z",
    "vx": "vx",
    "v_x": "vx",
    "xdot": "vx",
    "x_dot": "vx",
    "vy": "vy",
    "v_y": "vy",
    "ydot": "vy",
    "y_dot": "vy",
    "vz": "vz",
    "v_z": "vz",
    "zdot": "vz",
    "z_dot": "vz",
}


def _normalize_cartesian_component(component: str) -> str:
    """Return a canonical Cartesian position or velocity component name."""
    normalized = str(component).strip().lower().replace("-", "_").replace(" ", "_")
    try:
        return _CARTESIAN_COMPONENT_ALIASES[normalized]
    except KeyError as exc:
        raise ValueError("component must be one of x, y, z, vx, vy, or vz") from exc


def _cartesian_component_index(layout: Any, component: str) -> int:
    """Return one direct Cartesian component index for a state layout."""
    try:
        position_indices = layout.state_indices("position")
        velocity_indices = layout.state_indices("velocity")
    except KeyError as exc:
        raise ValueError(
            f"State layout {layout.name!r} does not expose a direct Cartesian "
            "position/velocity state"
        ) from exc
    component_indices = {
        "x": position_indices[0],
        "y": position_indices[1],
        "z": position_indices[2],
        "vx": velocity_indices[0],
        "vy": velocity_indices[1],
        "vz": velocity_indices[2],
    }
    return int(component_indices[component])


@dataclass(frozen=True, slots=True)
class State(Constraint):
    """Constrain a Cartesian boundary state."""

    kind: ClassVar[str] = "state"
    family: ClassVar[str] = "boundary_state"

    x: BoundaryState = BoundaryState(np.zeros(3), np.zeros(3))
    where: Where = "Front"
    groups: tuple[str, ...] = ("R", "V")

    def __post_init__(self) -> None:
        object.__setattr__(self, "where", _normalize_where(self.where))

    @property
    def value(self) -> dict[str, Any]:
        """Return the Cartesian state and selected groups."""
        return {"x": self.x, "groups": tuple(str(group) for group in self.groups)}

    def apply(self, phase: Any, context: ConstraintApplicationContext) -> None:
        """Fix the selected position, velocity, or time boundary groups."""
        if context.layout.name.endswith("relative_elements"):
            raise ValueError(
                "Cartesian State constraints are not native to a relative-element phase. "
                "Use constraints.relative_orbital_elements(...) or "
                "constraints.relative_orbital_element(...)."
            )

        groups = tuple(str(group) for group in self.groups)
        declared_phase = context.declared_phase
        previous = getattr(declared_phase, "previous", None)
        link = getattr(declared_phase, "link", None)
        linked_front_impulse = (
            self.where == "Front"
            and previous is not None
            and link is not None
            and not link.is_continuous()
        )
        has_impulse = any(
            getattr(variable, "kind", "") == "impulsive_delta_v"
            and getattr(variable, "where", "") == self.where
            for variable in getattr(declared_phase, "variables", ()) or ()
        ) or any(
            getattr(event, "kind", "") == "impulse" and getattr(event, "where", "") == self.where
            for event in getattr(declared_phase, "events", ()) or ()
        )
        if has_impulse and "V" in groups and not linked_front_impulse:
            groups = tuple(group for group in groups if group != "V")

        expressions = context.relative_expressions
        if expressions is not None:
            for group in groups:
                if group == "R":
                    residual = expressions.position - np.asarray(self.x.r_m, dtype=float)
                elif group == "V":
                    residual = expressions.velocity - np.asarray(self.x.v_mps, dtype=float)
                elif group in {"t", "time"}:
                    continue
                else:
                    raise ValueError(f"Unsupported State.groups element: {group!r}")
                phase.addEqualCon(self.where, residual, expressions.argument_indices)
            return

        values: list[float] = []
        applied_groups: list[str] = []
        for group in groups:
            if group == "R":
                values.extend(np.asarray(self.x.r_m, dtype=float).reshape(3))
                applied_groups.append("R")
            elif group == "V":
                values.extend(np.asarray(self.x.v_mps, dtype=float).reshape(3))
                applied_groups.append("V")
            elif group in {"t", "time"}:
                if context.phase_index == 0 and self.where == "Front":
                    applied_groups.append("t")
                    values.append(0.0)
            else:
                raise ValueError(f"Unsupported State.groups element: {group!r}")
        if applied_groups:
            phase.addBoundaryValue(
                self.where,
                applied_groups,
                np.asarray(values, dtype=float),
            )


@dataclass(frozen=True, slots=True)
class Position(Constraint):
    """Constrain a Cartesian boundary position."""

    kind: ClassVar[str] = "position"
    family: ClassVar[str] = "boundary_state"

    r_m: Sequence[float] = (0.0, 0.0, 0.0)
    where: Where = "Front"

    def __post_init__(self) -> None:
        object.__setattr__(self, "where", _normalize_where(self.where))

    @property
    def value(self) -> np.ndarray:
        """Return the constrained position as a three-vector."""
        return np.asarray(self.r_m, dtype=float).reshape(3)

    def apply(self, phase: Any, context: ConstraintApplicationContext) -> None:
        """Fix Cartesian position at the selected phase location."""
        if context.layout.name.endswith("relative_elements"):
            raise ValueError(
                "Cartesian Position constraints are not native to a relative-element phase. "
                "Use constraints.relative_orbital_element(...) instead."
            )
        position = np.asarray(self.r_m, dtype=float).reshape(3)
        if context.relative_expressions is None:
            phase.addBoundaryValue(self.where, ["R"], position)
            return
        phase.addEqualCon(
            self.where,
            context.relative_expressions.position - position,
            context.relative_expressions.argument_indices,
        )


@dataclass(frozen=True, slots=True)
class StateComponent(Constraint):
    """Constrain one Cartesian state component in the phase's native frame.

    Position components are ``x``, ``y``, and ``z``; velocity components are
    ``vx``, ``vy``, and ``vz``. Position targets and tolerances use meters,
    while velocity targets and tolerances use meters per second. The
    constraint is applied directly to the phase state without changing frames.
    """

    kind: ClassVar[str] = "state_component"
    family: ClassVar[str] = "boundary_state"

    component: str = "x"
    target: float = 0.0
    where: Where = "Front"
    tolerance: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "component",
            _normalize_cartesian_component(self.component),
        )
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
        """Apply one native Cartesian state component target."""
        index = _cartesian_component_index(context.layout, self.component)
        if self.tolerance is None:
            if self.where == "Path":
                argument = context.vector_functions.Arguments(1)
                phase.addEqualCon("Path", argument - self.target, [index])
                return
            phase.addBoundaryValue(
                self.where,
                [index],
                np.asarray([self.target], dtype=float),
            )
            return
        phase.addLUVarBound(
            self.where,
            index,
            self.target - self.tolerance,
            self.target + self.tolerance,
        )


@dataclass(frozen=True, slots=True)
class PeriodicState(Constraint):
    """Require selected Cartesian components to match at both phase ends.

    The equality is imposed directly between the phase's front and back state
    in its declared frame. Time is intentionally excluded: periodicity closes
    the physical state while allowing a positive orbit period. At least one
    independent front-boundary phase condition is normally needed to remove
    the arbitrary time shift of an autonomous periodic orbit.

    Args:
        components: Cartesian components to close. The default closes the full
            position and velocity state.
    """

    kind: ClassVar[str] = "periodic_state"
    family: ClassVar[str] = "boundary_state"
    where: ClassVar[str] = "FrontAndBack"

    components: tuple[str, ...] = ("x", "y", "z", "vx", "vy", "vz")

    def __post_init__(self) -> None:
        normalized = tuple(
            _normalize_cartesian_component(component) for component in self.components
        )
        if not normalized:
            raise ValueError("PeriodicState.components must not be empty")
        if len(set(normalized)) != len(normalized):
            raise ValueError("PeriodicState.components must be unique")
        object.__setattr__(self, "components", normalized)

    @property
    def value(self) -> dict[str, tuple[str, ...]]:
        """Return the components equated between the phase boundaries."""
        return {"components": self.components}

    def apply(self, phase: Any, context: ConstraintApplicationContext) -> None:
        """Equate selected native Cartesian components at both boundaries."""
        indices = [
            _cartesian_component_index(context.layout, component) for component in self.components
        ]
        arguments = context.vector_functions.Arguments(2 * len(indices))
        front = arguments.head(len(indices))
        back = arguments.tail(len(indices))
        phase.addEqualCon("FrontandBack", front - back, indices)


def state(x: BoundaryState, where: str = "Front", groups: Sequence[str] = ("R", "V")) -> State:
    """Create a boundary state constraint."""
    return State(x=x, where=where, groups=tuple(str(group) for group in groups))


def position(r_m: Sequence[float], where: str = "Front") -> Position:
    """Create a boundary position constraint."""
    return Position(r_m=r_m, where=where)


def state_component(
    component: str,
    target: float,
    *,
    where: str = "Front",
    tolerance: float | None = None,
) -> StateComponent:
    """Create a native-frame Cartesian component constraint.

    Args:
        component: Position component ``x``, ``y``, or ``z``; or velocity
            component ``vx``, ``vy``, or ``vz``. Common spellings such as
            ``xdot`` are normalized.
        target: Component target in meters or meters per second.
        where: ``"Front"``, ``"Back"``, or ``"Path"``.
        tolerance: Optional symmetric non-negative tolerance in the
            component's units. Omitting it creates an equality.

    Returns:
        A declarative constraint applied without a coordinate conversion.
    """
    return StateComponent(
        component=component,
        target=target,
        where=where,
        tolerance=tolerance,
    )


def periodic_state(
    components: Sequence[str] = ("x", "y", "z", "vx", "vy", "vz"),
) -> PeriodicState:
    """Create a direct front-to-back Cartesian periodicity constraint.

    Args:
        components: Cartesian components to equate between the phase
            boundaries. The default closes all six position/velocity
            components while leaving time unconstrained.

    Returns:
        A periodic-state declaration for the composable ASSET compiler.

    Notes:
        Autonomous periodic-orbit problems normally need an additional phase
        condition, such as a fixed front position component, to remove the
        arbitrary time shift around the orbit.
    """
    return PeriodicState(components=tuple(components))
