"""Inertial orbit shape, orientation, flight path and speed targets."""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np

from .base import (
    Constraint,
    ConstraintApplicationContext,
    ConstraintReportContext,
    Where,
    _apply_expression_target,
    _finite_float,
    _normalize_where,
    _optional_nonnegative_float,
)
from .cartesian import StateComponent
from .reporting import _report_row, _scalar_report_row


def _validate_inertial_orbital_context(context: ConstraintApplicationContext) -> None:
    """Reject two-body osculating elements in relative and CR3BP frames."""
    if context.is_relative_phase:
        raise ValueError("Inertial orbital-element constraints are not valid in a relative frame.")
    if context.cr3bp_system is not None:
        raise ValueError("Osculating two-body element constraints are not valid in a CR3BP frame.")


class OrbitalElementConstraint(Constraint):
    """Marker base class for orbital-element constraints."""

    family: ClassVar[str] = "orbital_element"

    @property
    @abstractmethod
    def element_name(self) -> str:
        """Human-readable orbital element name."""


@dataclass(frozen=True, slots=True)
class SemiMajorAxis(OrbitalElementConstraint):
    """Constrain semi-major axis in meters."""

    kind: ClassVar[str] = "semi_major_axis"

    a_m: float = 0.0
    where: Where = "Path"
    tol_m: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "where", _normalize_where(self.where))
        semi_major_axis_m = _finite_float("a_m", self.a_m)
        if semi_major_axis_m <= 0.0:
            raise ValueError("a_m must be > 0.")
        object.__setattr__(self, "a_m", semi_major_axis_m)
        tolerance_m = _optional_nonnegative_float("tol_m", self.tol_m)
        if tolerance_m is not None and tolerance_m >= semi_major_axis_m:
            raise ValueError("tol_m must be smaller than a_m.")
        object.__setattr__(self, "tol_m", tolerance_m)

    @property
    def element_name(self) -> str:
        """Return the compiler-facing element identifier."""
        return "semi_major_axis"

    @property
    def value(self) -> dict[str, float | None]:
        """Return the target and optional tolerance in meters."""
        return {"a_m": float(self.a_m), "tol_m": self.tol_m}

    def apply(self, phase: Any, context: ConstraintApplicationContext) -> None:
        """Apply the two-body specific-energy definition of semi-major axis."""
        _validate_inertial_orbital_context(context)
        vf = context.vector_functions
        mu_m3ps2 = float(context.mu_m3ps2)
        arguments = vf.Arguments(6)
        position, velocity = arguments.tolist([(0, 3), (3, 3)])
        radius = position.norm()
        speed = velocity.norm()
        specific_energy = 0.5 * speed**2 - mu_m3ps2 / radius
        semi_major_axis_m = -0.5 * mu_m3ps2 / specific_energy
        if self.tol_m is None:
            phase.addEqualCon(
                self.where,
                vf.stack([semi_major_axis_m - self.a_m]),
                range(0, 6),
            )
            return
        phase.addInequalCon(
            self.where,
            vf.stack([semi_major_axis_m - (self.a_m + self.tol_m)]),
            range(0, 6),
        )
        phase.addInequalCon(
            self.where,
            vf.stack([(self.a_m - self.tol_m) - semi_major_axis_m]),
            range(0, 6),
        )

    def report(self, context: ConstraintReportContext) -> list[dict[str, Any]]:
        """Report solved semi-major axis at the selected boundary."""
        if self.where not in {"Front", "Back"}:
            return []
        return [_orbital_report_row(self, context, self.a_m, self.tol_m, "a_m")]


@dataclass(frozen=True, slots=True)
class FlightPathAngle(Constraint):
    """Signed angle between velocity and the local horizontal, in degrees.

    Zero imposes r·v=0 without an eccentricity singularity. The residual uses
    sin(gamma), which is smooth and monotone for -90 < gamma < 90 degrees.
    """

    kind: ClassVar[str] = "flight_path_angle_deg"
    family: ClassVar[str] = "orbital_geometry"
    angle_deg: float = 0.0
    where: Where = "Path"
    tol_deg: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "where", _normalize_where(self.where))
        angle = _finite_float("angle_deg", self.angle_deg)
        tolerance = _optional_nonnegative_float("tol_deg", self.tol_deg)
        if abs(angle) >= 90 or abs(angle) + (tolerance or 0) >= 90:
            raise ValueError(
                "Flight-path angle and its tolerance must lie strictly inside (-90,90) degrees."
            )
        object.__setattr__(self, "angle_deg", angle)
        object.__setattr__(self, "tol_deg", tolerance)

    @property
    def value(self):
        return {"angle_deg": self.angle_deg, "tol_deg": self.tol_deg}

    def apply(self, phase, context):
        _validate_inertial_orbital_context(context)
        vf = context.vector_functions
        r, v = vf.Arguments(6).tolist([(0, 3), (3, 3)])
        sine = r.dot(v) / (r.norm() * v.norm())
        if self.tol_deg is None or self.tol_deg == 0:
            phase.addEqualCon(
                self.where, vf.stack([sine - np.sin(np.deg2rad(self.angle_deg))]), range(6)
            )
        else:
            phase.addInequalCon(
                self.where,
                vf.stack([sine - np.sin(np.deg2rad(self.angle_deg + self.tol_deg))]),
                range(6),
            )
            phase.addInequalCon(
                self.where,
                vf.stack([np.sin(np.deg2rad(self.angle_deg - self.tol_deg)) - sine]),
                range(6),
            )

    def report(self, context):
        rows = np.asarray(context.phase_trajectory)
        rows = rows[:1] if self.where == "Front" else rows[-1:] if self.where == "Back" else rows
        sine = (
            np.sum(rows[:, :3] * rows[:, 3:6], axis=1)
            / np.linalg.norm(rows[:, :3], axis=1)
            / np.linalg.norm(rows[:, 3:6], axis=1)
        )
        return [
            _scalar_report_row(
                self,
                context,
                name=self.kind,
                target=self.angle_deg,
                tolerance=self.tol_deg or 1e-6,
                values=np.rad2deg(np.arcsin(np.clip(sine, -1, 1))),
            )
        ]


@dataclass(frozen=True, slots=True)
class VelocityMagnitude(Constraint):
    """Inertial speed target, or local circular speed when speed_mps is None."""

    kind: ClassVar[str] = "velocity_magnitude"
    family: ClassVar[str] = "orbital_geometry"
    speed_mps: float | None = None
    where: Where = "Path"
    tol_mps: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "where", _normalize_where(self.where))
        if self.speed_mps is not None:
            speed = _finite_float("speed_mps", self.speed_mps)
            if speed <= 0:
                raise ValueError("speed_mps must be positive.")
            object.__setattr__(self, "speed_mps", speed)
        object.__setattr__(self, "tol_mps", _optional_nonnegative_float("tol_mps", self.tol_mps))

    @property
    def value(self):
        return {"speed_mps": self.speed_mps, "tol_mps": self.tol_mps}

    def apply(self, phase, context):
        _validate_inertial_orbital_context(context)
        vf = context.vector_functions
        r, v = vf.Arguments(6).tolist([(0, 3), (3, 3)])
        target = (
            self.speed_mps if self.speed_mps is not None else vf.sqrt(context.mu_m3ps2 / r.norm())
        )
        _apply_expression_target(
            phase,
            context,
            where=self.where,
            residual=vf.stack([v.norm() - target]),
            argument_indices=range(6),
            tolerance=self.tol_mps,
        )

    def report(self, context):
        rows = np.asarray(context.phase_trajectory)
        rows = rows[:1] if self.where == "Front" else rows[-1:] if self.where == "Back" else rows
        speed = np.linalg.norm(rows[:, 3:6], axis=1)
        if self.speed_mps is None:
            speed = speed - np.sqrt(context.mu_m3ps2 / np.linalg.norm(rows[:, :3], axis=1))
        return [
            _scalar_report_row(
                self,
                context,
                name="circular_speed" if self.speed_mps is None else self.kind,
                target=self.speed_mps or 0,
                tolerance=self.tol_mps or 1e-5,
                values=speed,
            )
        ]


@dataclass(frozen=True, slots=True)
class Eccentricity(OrbitalElementConstraint):
    """Constrain orbital eccentricity.

    An exact zero target uses zero flight-path angle and local circular speed,
    avoiding the zero derivative of eccentricity squared at circularity.
    """

    kind: ClassVar[str] = "eccentricity"

    e: float = 0.0
    where: Where = "Path"
    tol: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "where", _normalize_where(self.where))
        eccentricity_value = _finite_float("e", self.e)
        if not (0.0 <= eccentricity_value < 1.0):
            raise ValueError("Eccentricity constraint requires 0 <= e < 1.")
        object.__setattr__(self, "e", eccentricity_value)
        tolerance = _optional_nonnegative_float("tol", self.tol)
        if eccentricity_value == 0 and tolerance not in (None, 0.0):
            raise ValueError(
                "For a circular tolerance band, set flight_path_angle_deg and velocity_magnitude tolerances explicitly."
            )
        if eccentricity_value > 0 and tolerance is not None and tolerance >= eccentricity_value:
            raise ValueError("tol must be smaller than e for eccentricity constraints.")
        object.__setattr__(self, "tol", tolerance)

    @property
    def element_name(self) -> str:
        """Return the compiler-facing element identifier."""
        return "eccentricity"

    @property
    def value(self) -> dict[str, float | None]:
        """Return the dimensionless target and optional tolerance."""
        return {"e": float(self.e), "tol": self.tol}

    def apply(self, phase: Any, context: ConstraintApplicationContext) -> None:
        """Apply eccentricity through its non-negative squared expression."""
        _validate_inertial_orbital_context(context)
        if self.e == 0:
            FlightPathAngle(where=self.where).apply(phase, context)
            VelocityMagnitude(speed_mps=None, where=self.where).apply(phase, context)
            return
        vf = context.vector_functions
        mu_m3ps2 = float(context.mu_m3ps2)
        arguments = vf.Arguments(6)
        position, velocity = arguments.tolist([(0, 3), (3, 3)])
        angular_momentum = position.cross(velocity)
        radius = position.norm()
        speed = velocity.norm()
        specific_energy = 0.5 * speed**2 - mu_m3ps2 / radius
        angular_momentum_sq = angular_momentum.dot(angular_momentum)
        eccentricity_sq = 1.0 + (2.0 * specific_energy * angular_momentum_sq) / mu_m3ps2**2
        if self.tol is None:
            phase.addEqualCon(
                self.where,
                vf.stack([eccentricity_sq - self.e**2]),
                range(0, 6),
            )
            return
        phase.addInequalCon(
            self.where,
            vf.stack([eccentricity_sq - (self.e + self.tol) ** 2]),
            range(0, 6),
        )
        phase.addInequalCon(
            self.where,
            vf.stack([(self.e - self.tol) ** 2 - eccentricity_sq]),
            range(0, 6),
        )

    def report(self, context: ConstraintReportContext) -> list[dict[str, Any]]:
        """Report solved eccentricity at the selected boundary."""
        if self.where not in {"Front", "Back"}:
            return []
        return [_orbital_report_row(self, context, self.e, self.tol, "e")]


@dataclass(frozen=True, slots=True)
class InclinationDeg(OrbitalElementConstraint):
    """Constrain orbital inclination in degrees.

    Exact 0/180 degree targets use z=vz=0 plus angular-momentum sense, rather
    than a direction-cosine equality whose gradient vanishes at the pole.
    """

    kind: ClassVar[str] = "inclination_deg"

    inc_deg: float = 0.0
    where: Where = "Path"
    tol_deg: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "where", _normalize_where(self.where))
        inclination_deg = _finite_float("inc_deg", self.inc_deg)
        if not (0.0 <= inclination_deg <= 180.0):
            raise ValueError("Inclination constraint requires 0 <= inc_deg <= 180.")
        object.__setattr__(self, "inc_deg", inclination_deg)
        tolerance_deg = _optional_nonnegative_float("tol_deg", self.tol_deg)
        if inclination_deg in (0, 180) and tolerance_deg not in (None, 0.0):
            raise ValueError("For an equatorial tolerance band, constrain z and vz explicitly.")
        if (
            inclination_deg not in (0, 180)
            and tolerance_deg is not None
            and tolerance_deg >= min(inclination_deg, 180.0 - inclination_deg)
        ):
            raise ValueError("tol_deg is too large for the requested inclination target.")
        object.__setattr__(self, "tol_deg", tolerance_deg)

    @property
    def element_name(self) -> str:
        """Return the compiler-facing element identifier."""
        return "inclination_deg"

    @property
    def value(self) -> dict[str, float | None]:
        """Return the target and optional tolerance in degrees."""
        return {"inc_deg": float(self.inc_deg), "tol_deg": self.tol_deg}

    def apply(self, phase: Any, context: ConstraintApplicationContext) -> None:
        """Constrain the orbital plane and select the direction of motion."""
        _validate_inertial_orbital_context(context)
        vf = context.vector_functions
        arguments = vf.Arguments(6)
        position, velocity = arguments.tolist([(0, 3), (3, 3)])
        angular_momentum = position.cross(velocity)
        if self.inc_deg in (0, 180):
            StateComponent("z", 0.0, where=self.where).apply(phase, context)
            StateComponent("vz", 0.0, where=self.where).apply(phase, context)
            # Only the sign of h_z matters. Normalizing by |h| gives a zero
            # gradient at either pole, making derivative-based scaling ill-conditioned.
            sense = 1.0 if self.inc_deg == 0 else -1.0
            phase.addInequalCon(self.where, vf.stack([-sense * angular_momentum[2]]), range(6))
            return
        inclination_cosine = angular_momentum.normalized()[2]
        target_cosine = float(np.cos(np.deg2rad(self.inc_deg)))
        if self.tol_deg is None:
            phase.addEqualCon(
                self.where,
                vf.stack([inclination_cosine - target_cosine]),
                range(0, 6),
            )
            return
        upper_cosine = float(np.cos(np.deg2rad(self.inc_deg - self.tol_deg)))
        lower_cosine = float(np.cos(np.deg2rad(self.inc_deg + self.tol_deg)))
        phase.addInequalCon(
            self.where,
            vf.stack([inclination_cosine - upper_cosine]),
            range(0, 6),
        )
        phase.addInequalCon(
            self.where,
            vf.stack([lower_cosine - inclination_cosine]),
            range(0, 6),
        )

    def report(self, context: ConstraintReportContext) -> list[dict[str, Any]]:
        """Report solved inclination at the selected boundary."""
        if self.where not in {"Front", "Back"}:
            return []
        return [
            _orbital_report_row(
                self,
                context,
                self.inc_deg,
                self.tol_deg,
                "inc_deg",
            )
        ]


def _orbital_report_row(
    constraint: OrbitalElementConstraint,
    context: ConstraintReportContext,
    target: float,
    tolerance: float | None,
    element_key: str,
) -> dict[str, float | str | bool]:
    """Evaluate one osculating orbital element at a solved boundary."""
    from ..astro.kepler import cartesian_to_classic

    trajectory = np.asarray(context.phase_trajectory, dtype=float)
    row = trajectory[0] if constraint.where == "Front" else trajectory[-1]
    actual_elements = cartesian_to_classic(
        r_m=row[0:3],
        v_mps=row[3:6],
        mu_m3ps2=context.mu_m3ps2,
    )
    actual = float(actual_elements[element_key])
    error = actual - float(target)
    declared_tolerance = float(tolerance) if tolerance is not None else 1.0e-6
    numerical_tolerance = declared_tolerance + max(
        1.0e-9,
        1.0e-7 * max(1.0, abs(float(target))),
    )
    return _report_row(
        constraint,
        context,
        name=constraint.kind,
        target=target,
        actual=actual,
        error=error,
        tolerance=declared_tolerance,
        satisfied=abs(error) <= numerical_tolerance,
    )


def semi_major_axis(a_m: float, where: str = "Path", tol_m: float | None = None) -> SemiMajorAxis:
    """Create a semi-major-axis constraint."""
    return SemiMajorAxis(a_m=a_m, where=where, tol_m=tol_m)


def flight_path_angle_deg(
    angle_deg: float = 0.0, where: str = "Path", tol_deg: float | None = None
) -> FlightPathAngle:
    """Target the signed flight-path angle; zero means locally horizontal flight."""
    return FlightPathAngle(angle_deg, where, tol_deg)


def velocity_magnitude(
    speed_mps: float, where: str = "Path", tol_mps: float | None = None
) -> VelocityMagnitude:
    """Target inertial speed in m/s, independently of velocity direction."""
    return VelocityMagnitude(speed_mps, where, tol_mps)


def circular_speed(where: str = "Path", tol_mps: float | None = None) -> VelocityMagnitude:
    """Target sqrt(mu/r) at the current radius; pair with zero FPA for e=0."""
    return VelocityMagnitude(None, where, tol_mps)


def eccentricity(e: float, where: str = "Path", tol: float | None = None) -> Eccentricity:
    """Create an eccentricity constraint."""
    return Eccentricity(e=e, where=where, tol=tol)


def inclination_deg(
    inc_deg: float, where: str = "Path", tol_deg: float | None = None
) -> InclinationDeg:
    """Create an inclination constraint."""
    return InclinationDeg(inc_deg=inc_deg, where=where, tol_deg=tol_deg)
