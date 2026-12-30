"""Range, approach and illumination constraints."""

from __future__ import annotations

from collections.abc import Sequence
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
)
from .reporting import _report_row, _values_at_location


@dataclass(frozen=True, slots=True)
class MinRadius(Constraint):
    """Constrain the trajectory radius norm from below."""

    kind: ClassVar[str] = "min_radius"
    family: ClassVar[str] = "path_geometry"

    r_min_m: float = 0.0
    where: Where = "Path"

    def __post_init__(self) -> None:
        object.__setattr__(self, "where", _normalize_where(self.where))

    @property
    def value(self) -> float:
        """Return the minimum radius in meters."""
        return float(self.r_min_m)

    def apply(self, phase: Any, context: ConstraintApplicationContext) -> None:
        """Apply a lower bound to the Cartesian position norm."""
        if context.layout.has_state_group("relative_elements"):
            raise ValueError(
                "Minimum Cartesian range is not a native relative-element constraint; "
                "select a RIC formulation."
            )
        if context.relative_expressions is None:
            phase.addLowerNormBound(self.where, "R", self.r_min_m)
            return
        position = context.relative_expressions.position
        violation = self.r_min_m**2 - position.dot(position)
        phase.addInequalCon(
            self.where,
            context.vector_functions.stack([violation]),
            context.relative_expressions.argument_indices,
        )


def _unit_vector(name: str, value: Sequence[float]) -> np.ndarray:
    vector = np.asarray(value, dtype=float).reshape(3)
    if not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must contain finite values")
    magnitude = float(np.linalg.norm(vector))
    if magnitude <= 0.0:
        raise ValueError(f"{name} must have non-zero norm")
    return vector / magnitude


def _finite_vec3(name: str, value: Sequence[float]) -> np.ndarray:
    vector = np.asarray(value, dtype=float).reshape(3)
    if not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must contain finite values")
    return vector


def _relative_position_expression(
    context: ConstraintApplicationContext,
) -> tuple[Any, tuple[int, ...]]:
    """Return the public relative position expression and phase indices."""
    if context.relative_expressions is not None:
        return (
            context.relative_expressions.position,
            tuple(context.relative_expressions.argument_indices),
        )
    if context.layout.has_state_group("relative_elements"):
        raise ValueError(
            "Cartesian relative-geometry constraints require a native RIC or "
            "coupled-ECI propagation mode; they are not defined directly on relative elements."
        )
    return (
        context.vector_functions.Arguments(3),
        tuple(context.layout.state_indices("position")),
    )


def _apply_angle_bounds(
    phase: Any,
    vf: Any,
    where: str,
    offset: Any,
    direction: Any,
    min_angle_deg: float,
    max_angle_deg: float,
    argument_indices: Sequence[int],
    *,
    scale_direction_norm: bool = True,
) -> None:
    """Apply angle bounds without inverse-trigonometric vector functions."""
    distance = offset.norm()
    direction_norm = (
        direction.norm() if scale_direction_norm and hasattr(direction, "norm") else 1.0
    )
    projection = offset.dot(direction)
    min_cosine = float(np.cos(np.deg2rad(min_angle_deg)))
    max_cosine = float(np.cos(np.deg2rad(max_angle_deg)))
    scale = distance * direction_norm
    indices = tuple(int(index) for index in argument_indices)
    phase.addInequalCon(
        where,
        vf.stack([max_cosine * scale - projection]),
        indices,
    )
    phase.addInequalCon(
        where,
        vf.stack([projection - min_cosine * scale]),
        indices,
    )


@dataclass(frozen=True, slots=True)
class KeepOutSphere(Constraint):
    """Keep Cartesian position outside a sphere centered in the phase frame."""

    kind: ClassVar[str] = "keep_out_sphere"
    family: ClassVar[str] = "relative_geometry"

    radius_m: float = 0.0
    center_m: Sequence[float] = (0.0, 0.0, 0.0)
    where: Where = "Path"

    def __post_init__(self) -> None:
        object.__setattr__(self, "where", _normalize_where(self.where))
        radius = _finite_float("radius_m", self.radius_m)
        if radius <= 0.0:
            raise ValueError("radius_m must be > 0")
        object.__setattr__(self, "radius_m", radius)
        object.__setattr__(self, "center_m", _finite_vec3("center_m", self.center_m))

    @property
    def value(self) -> dict[str, Any]:
        """Return the keep-out radius and center."""
        return {"radius_m": self.radius_m, "center_m": self.center_m}

    def apply(self, phase: Any, context: ConstraintApplicationContext) -> None:
        """Apply ``radius² - ||position - center||² <= 0``."""
        position, indices = _relative_position_expression(context)
        offset = position - np.asarray(self.center_m, dtype=float)
        violation = self.radius_m**2 - offset.dot(offset)
        phase.addInequalCon(
            self.where,
            context.vector_functions.stack([violation]),
            indices,
        )

    def report(self, context: ConstraintReportContext) -> list[dict[str, Any]]:
        """Report the minimum solved separation from the keep-out center."""
        positions = _positions_at_location(context.phase_trajectory, self.where)
        actual = float(np.min(np.linalg.norm(positions - self.center_m, axis=1)))
        tolerance = max(1.0e-6, 1.0e-7 * self.radius_m)
        return [
            _report_row(
                self,
                context,
                name="keep_out_sphere",
                target=self.radius_m,
                actual=actual,
                error=actual - self.radius_m,
                tolerance=tolerance,
                satisfied=actual >= self.radius_m - tolerance,
            )
        ]


@dataclass(frozen=True, slots=True)
class ApproachCone(Constraint):
    """Keep position inside a one-sided cone extending from a vertex."""

    kind: ClassVar[str] = "approach_cone"
    family: ClassVar[str] = "relative_geometry"

    axis: Sequence[float] = (1.0, 0.0, 0.0)
    half_angle_deg: float = 30.0
    vertex_m: Sequence[float] = (0.0, 0.0, 0.0)
    where: Where = "Path"

    def __post_init__(self) -> None:
        object.__setattr__(self, "where", _normalize_where(self.where))
        half_angle = _finite_float("half_angle_deg", self.half_angle_deg)
        if not (0.0 < half_angle < 90.0):
            raise ValueError("half_angle_deg must satisfy 0 < angle < 90")
        object.__setattr__(self, "half_angle_deg", half_angle)
        object.__setattr__(self, "axis", _unit_vector("axis", self.axis))
        object.__setattr__(self, "vertex_m", _finite_vec3("vertex_m", self.vertex_m))

    @property
    def value(self) -> dict[str, Any]:
        """Return the normalized cone declaration."""
        return {
            "axis": self.axis,
            "half_angle_deg": self.half_angle_deg,
            "vertex_m": self.vertex_m,
        }

    def apply(self, phase: Any, context: ConstraintApplicationContext) -> None:
        """Apply the cone-angle inequality and retain its forward half."""
        position, indices = _relative_position_expression(context)
        offset = position - np.asarray(self.vertex_m, dtype=float)
        axial_distance = offset.dot(np.asarray(self.axis, dtype=float))
        cosine_sq = float(np.cos(np.deg2rad(self.half_angle_deg)) ** 2)
        cone_violation = cosine_sq * offset.dot(offset) - axial_distance**2
        vf = context.vector_functions
        phase.addInequalCon(self.where, vf.stack([cone_violation]), indices)
        phase.addInequalCon(self.where, vf.stack([-axial_distance]), indices)

    def report(self, context: ConstraintReportContext) -> list[dict[str, Any]]:
        """Report the maximum solved angle from the cone axis."""
        positions = _positions_at_location(context.phase_trajectory, self.where)
        angles = _angles_deg(positions - self.vertex_m, np.asarray(self.axis, dtype=float))
        actual = float(np.max(angles)) if angles.size else float("nan")
        tolerance = 1.0e-4
        return [
            _report_row(
                self,
                context,
                name="approach_cone",
                target=self.half_angle_deg,
                actual=actual,
                error=actual - self.half_angle_deg,
                tolerance=tolerance,
                satisfied=bool(np.isfinite(actual) and actual <= self.half_angle_deg + tolerance),
            )
        ]


@dataclass(frozen=True, slots=True)
class LightingAngle(Constraint):
    """Bound the angle from position to a fixed illumination direction.

    ``sun_direction`` is expressed in the same frame as the phase position and
    points from the constraint origin toward the light source.
    """

    kind: ClassVar[str] = "lighting_angle"
    family: ClassVar[str] = "relative_geometry"

    sun_direction: Sequence[float] = (1.0, 0.0, 0.0)
    min_angle_deg: float = 0.0
    max_angle_deg: float = 180.0
    origin_m: Sequence[float] = (0.0, 0.0, 0.0)
    where: Where = "Path"

    def __post_init__(self) -> None:
        object.__setattr__(self, "where", _normalize_where(self.where))
        minimum = _finite_float("min_angle_deg", self.min_angle_deg)
        maximum = _finite_float("max_angle_deg", self.max_angle_deg)
        if not (0.0 <= minimum < maximum <= 180.0):
            raise ValueError("lighting angles must satisfy 0 <= min < max <= 180")
        object.__setattr__(self, "min_angle_deg", minimum)
        object.__setattr__(self, "max_angle_deg", maximum)
        object.__setattr__(
            self,
            "sun_direction",
            _unit_vector("sun_direction", self.sun_direction),
        )
        object.__setattr__(self, "origin_m", _finite_vec3("origin_m", self.origin_m))

    @property
    def value(self) -> dict[str, Any]:
        """Return the fixed-direction lighting declaration."""
        return {
            "sun_direction": self.sun_direction,
            "min_angle_deg": self.min_angle_deg,
            "max_angle_deg": self.max_angle_deg,
            "origin_m": self.origin_m,
        }

    def apply(self, phase: Any, context: ConstraintApplicationContext) -> None:
        """Apply lower and upper angle bounds to a fixed light direction."""
        position, indices = _relative_position_expression(context)
        offset = position - np.asarray(self.origin_m, dtype=float)
        _apply_angle_bounds(
            phase,
            context.vector_functions,
            self.where,
            offset,
            np.asarray(self.sun_direction, dtype=float),
            self.min_angle_deg,
            self.max_angle_deg,
            indices,
        )

    def report(self, context: ConstraintReportContext) -> list[dict[str, Any]]:
        """Report solved extrema of the fixed-direction lighting angle."""
        positions = _positions_at_location(context.phase_trajectory, self.where)
        angles = _angles_deg(
            positions - self.origin_m,
            np.asarray(self.sun_direction, dtype=float),
        )
        return _angle_report_rows(self, context, angles, "lighting")


@dataclass(frozen=True, slots=True)
class SolarPhaseAngle(Constraint):
    """Bound the relative position angle to the ephemeris Sun direction.

    Unlike :class:`LightingAngle`, the direction is not stored as a fixed
    vector.  The composable relative-motion compiler samples the bundled SPICE
    BSP at ``Mission.initial_epoch`` and rotates the Sun line into the chief's
    RIC frame throughout the phase.  CWH dynamics must therefore provide a
    chief initial inertial state.
    """

    kind: ClassVar[str] = "solar_phase_angle"
    family: ClassVar[str] = "relative_geometry"

    min_angle_deg: float = 0.0
    max_angle_deg: float = 180.0
    origin_m: Sequence[float] = (0.0, 0.0, 0.0)
    where: Where = "Path"

    def __post_init__(self) -> None:
        object.__setattr__(self, "where", _normalize_where(self.where))
        minimum = _finite_float("min_angle_deg", self.min_angle_deg)
        maximum = _finite_float("max_angle_deg", self.max_angle_deg)
        if not (0.0 <= minimum < maximum <= 180.0):
            raise ValueError("solar phase angles must satisfy 0 <= min < max <= 180")
        object.__setattr__(self, "min_angle_deg", minimum)
        object.__setattr__(self, "max_angle_deg", maximum)
        object.__setattr__(self, "origin_m", _finite_vec3("origin_m", self.origin_m))

    @property
    def value(self) -> dict[str, Any]:
        """Return solar-phase angle bounds and origin."""
        return {
            "min_angle_deg": self.min_angle_deg,
            "max_angle_deg": self.max_angle_deg,
            "origin_m": self.origin_m,
        }

    def apply(self, phase: Any, context: ConstraintApplicationContext) -> None:
        """Apply angle bounds to the time-varying SPICE Sun line in RIC."""
        vf = context.vector_functions
        expressions = context.relative_expressions
        if expressions is not None:
            if context.solar_position_table is None:
                raise ValueError("SolarPhaseAngle requires a SPICE-derived ECI Sun position table")
            offset_ric = expressions.position - np.asarray(self.origin_m, dtype=float)
            sun_line_eci = (
                context.solar_position_table(expressions.time) - expressions.chief_position
            )
            sun_line_ric = vf.stack(
                [
                    expressions.radial_axis.dot(sun_line_eci),
                    expressions.in_track_axis.dot(sun_line_eci),
                    expressions.cross_track_axis.dot(sun_line_eci),
                ]
            )
            _apply_angle_bounds(
                phase,
                vf,
                self.where,
                offset_ric,
                sun_line_ric,
                self.min_angle_deg,
                self.max_angle_deg,
                expressions.argument_indices,
            )
            return

        if context.layout.has_state_group("relative_elements"):
            raise ValueError(
                "Cartesian relative-geometry constraints require a native RIC or "
                "coupled-ECI propagation mode; they are not defined directly on "
                "relative elements."
            )
        if context.solar_direction_table is None:
            raise ValueError("SolarPhaseAngle requires a SPICE-derived RIC direction table")
        position_time = vf.Arguments(4)
        offset = position_time.head(3) - np.asarray(self.origin_m, dtype=float)
        sun_direction = context.solar_direction_table(position_time[3])
        _apply_angle_bounds(
            phase,
            vf,
            self.where,
            offset,
            sun_direction,
            self.min_angle_deg,
            self.max_angle_deg,
            (*context.layout.state_indices("position"), context.layout.time_column),
            scale_direction_norm=False,
        )

    def report(self, context: ConstraintReportContext) -> list[dict[str, Any]]:
        """Report solved extrema of the time-varying solar phase angle."""
        if context.solar_direction_at is None:
            raise ValueError("SolarPhaseAngle reporting requires SPICE-derived RIC directions")
        trajectory = np.asarray(context.phase_trajectory, dtype=float)
        positions = _positions_at_location(trajectory, self.where)
        times = _values_at_location(trajectory[:, 6], self.where)
        directions = np.asarray(context.solar_direction_at(times), dtype=float).reshape(-1, 3)
        angles = _angles_between_deg(positions - self.origin_m, directions)
        return _angle_report_rows(self, context, angles, "solar_phase")


def _positions_at_location(trajectory: np.ndarray, where: str) -> np.ndarray:
    """Select Cartesian positions at a constraint location."""
    positions = np.asarray(trajectory, dtype=float)[:, 0:3]
    return _values_at_location(positions, where)


def _angles_deg(vectors: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Return angles from non-zero vectors to one unit direction."""
    norms = np.linalg.norm(vectors, axis=1)
    valid = norms > 1.0e-12
    if not np.any(valid):
        return np.empty(0, dtype=float)
    cosines = (vectors[valid] @ direction) / norms[valid]
    return np.rad2deg(np.arccos(np.clip(cosines, -1.0, 1.0)))


def _angles_between_deg(vectors: np.ndarray, directions: np.ndarray) -> np.ndarray:
    """Return row-wise angles between pairs of non-zero vectors."""
    vector_norms = np.linalg.norm(vectors, axis=1)
    direction_norms = np.linalg.norm(directions, axis=1)
    valid = (vector_norms > 1.0e-12) & (direction_norms > 1.0e-12)
    if not np.any(valid):
        return np.empty(0, dtype=float)
    cosines = np.sum(vectors[valid] * directions[valid], axis=1) / (
        vector_norms[valid] * direction_norms[valid]
    )
    return np.rad2deg(np.arccos(np.clip(cosines, -1.0, 1.0)))


def _angle_report_rows(
    constraint: LightingAngle | SolarPhaseAngle,
    context: ConstraintReportContext,
    angles: np.ndarray,
    name_prefix: str,
) -> list[dict[str, Any]]:
    """Report minimum and maximum values for an angle-band constraint."""
    if angles.size:
        minimum_actual = float(np.min(angles))
        maximum_actual = float(np.max(angles))
    else:
        minimum_actual = maximum_actual = float("nan")
    tolerance = 1.0e-4
    return [
        _report_row(
            constraint,
            context,
            name=f"{name_prefix}_min_angle_deg",
            target=constraint.min_angle_deg,
            actual=minimum_actual,
            error=minimum_actual - constraint.min_angle_deg,
            tolerance=tolerance,
            satisfied=bool(
                np.isfinite(minimum_actual)
                and minimum_actual >= constraint.min_angle_deg - tolerance
            ),
        ),
        _report_row(
            constraint,
            context,
            name=f"{name_prefix}_max_angle_deg",
            target=constraint.max_angle_deg,
            actual=maximum_actual,
            error=maximum_actual - constraint.max_angle_deg,
            tolerance=tolerance,
            satisfied=bool(
                np.isfinite(maximum_actual)
                and maximum_actual <= constraint.max_angle_deg + tolerance
            ),
        ),
    ]


def min_radius(r_min_m: float, where: str = "Path") -> MinRadius:
    """Create a minimum-radius constraint."""
    return MinRadius(r_min_m=r_min_m, where=where)


def keep_out_sphere(
    radius_m: float,
    *,
    center_m: Sequence[float] = (0.0, 0.0, 0.0),
    where: str = "Path",
) -> KeepOutSphere:
    """Create an offset spherical keep-out-zone constraint."""
    return KeepOutSphere(radius_m=radius_m, center_m=center_m, where=where)


def approach_cone(
    axis: Sequence[float],
    half_angle_deg: float,
    *,
    vertex_m: Sequence[float] = (0.0, 0.0, 0.0),
    where: str = "Path",
) -> ApproachCone:
    """Create a one-sided conical approach-corridor constraint."""
    return ApproachCone(
        axis=axis,
        half_angle_deg=half_angle_deg,
        vertex_m=vertex_m,
        where=where,
    )


def lighting_angle(
    sun_direction: Sequence[float],
    *,
    min_angle_deg: float = 0.0,
    max_angle_deg: float = 180.0,
    origin_m: Sequence[float] = (0.0, 0.0, 0.0),
    where: str = "Path",
) -> LightingAngle:
    """Create a fixed-direction lighting-angle constraint."""
    return LightingAngle(
        sun_direction=sun_direction,
        min_angle_deg=min_angle_deg,
        max_angle_deg=max_angle_deg,
        origin_m=origin_m,
        where=where,
    )


def solar_phase_angle(
    *,
    min_angle_deg: float = 0.0,
    max_angle_deg: float = 180.0,
    origin_m: Sequence[float] = (0.0, 0.0, 0.0),
    where: str = "Path",
) -> SolarPhaseAngle:
    """Create an ephemeris-driven RIC solar-phase-angle constraint."""
    return SolarPhaseAngle(
        min_angle_deg=min_angle_deg,
        max_angle_deg=max_angle_deg,
        origin_m=origin_m,
        where=where,
    )
