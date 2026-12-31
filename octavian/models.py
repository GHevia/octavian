"""High-level configuration models.

These classes exist to keep user scripts readable while still allowing
advanced solving behavior (continuation / retries) via sensible defaults.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .bodies import CelestialBody
from .bodies import resolve as resolve_body
from .coordinates import EARTH_INERTIAL, CoordinateFrame, SolverScaling
from .forces import SOLAR_PRESSURE_AT_1_AU_NPM2, ExponentialAtmosphere
from .gravity import SphericalHarmonics
from .spacecraft import Spacecraft
from .specs import BoundaryState

if TYPE_CHECKING:
    from .cislunar import CR3BPSystem
    from .dynamics import DynamicsModel
    from .relative import ClohessyWiltshire, NonlinearRelative


@dataclass(frozen=True, slots=True)
class Perturbations:
    """Perturbation flags for translational dynamics.

    The composable ASSET backend supports the core Earth-orbit perturbations:
    J2 or a spherical-harmonic field, lunar and solar third-body gravity,
    exponential-atmosphere cannonball
    drag, and cannonball solar radiation pressure. ``moon`` and ``sun`` are
    convenience flags; ``third_bodies=("moon", "sun")`` remains accepted for
    scripts that prefer a body list.

    Args:
        j2: Enable central-body J2.
        spherical_harmonics: Fully normalized gravity field; mutually exclusive with j2.
        moon: Enable lunar third-body gravity.
        sun: Enable solar third-body gravity.
        srp: Enable cannonball solar radiation pressure. This does not
            implicitly enable solar third-body gravity.
        drag: Enable exponential-atmosphere cannonball drag.
        third_bodies: Additional normalized third-body gravity names.
        atmosphere: Atmosphere used by drag. ``None`` selects Octavian's
            simple Earth model for Earth-centered dynamics; non-Earth central
            bodies must supply a model explicitly.
        solar_pressure_at_1au_Npm2: Radiation pressure at one astronomical unit.
    """

    j2: bool = False
    moon: bool = False
    sun: bool = False
    srp: bool = False
    drag: bool = False
    third_bodies: tuple[str, ...] = ()
    atmosphere: ExponentialAtmosphere | None = None
    solar_pressure_at_1au_Npm2: float = SOLAR_PRESSURE_AT_1_AU_NPM2
    spherical_harmonics: SphericalHarmonics | None = None

    def __post_init__(self) -> None:
        if self.spherical_harmonics is not None:
            if not isinstance(self.spherical_harmonics, SphericalHarmonics):
                raise TypeError("spherical_harmonics must be a SphericalHarmonics model")
            if self.j2:
                raise ValueError(
                    "Choose spherical_harmonics or j2; a harmonic field already includes C20"
                )
        pressure = float(self.solar_pressure_at_1au_Npm2)
        if not math.isfinite(pressure) or pressure <= 0.0:
            raise ValueError("solar_pressure_at_1au_Npm2 must be finite and positive")
        object.__setattr__(self, "solar_pressure_at_1au_Npm2", pressure)

    def active_third_bodies(self) -> tuple[str, ...]:
        """Return normalized third-body names requested by this config."""
        names: list[str] = []
        if self.moon:
            names.append("moon")
        if self.sun:
            names.append("sun")
        for body in self.third_bodies:
            normalized = str(body).strip().lower().replace("-", "_")
            if normalized in {"luna", "earth_moon"}:
                normalized = "moon"
            if normalized not in names:
                names.append(normalized)
        return tuple(names)


@dataclass(slots=True)
class Dynamics:
    """Environment and dynamics configuration.

    ``model`` selects a built-in formulation such as CWH or an implementation
    of :class:`octavian.dynamics.DynamicsModel`. A custom model validates the
    phase, describes its state layout and constructs a fresh ASSET ODE. ``frame``
    records the meaning of Cartesian states throughout compilation and
    reporting. ``scaling`` optionally overrides the solver's automatic
    characteristic units while preserving SI inputs and outputs.
    ``cr3bp_dimensional`` records whether a CR3BP phase uses SI or canonical
    variables and is set by :meth:`Dynamics.cr3bp`.
    A spherical-harmonic field with published GM supplies ``mu_m3ps2``
    automatically, taking precedence over general central-body constants.
    ``third_body_table_margin_s`` extends Sun/Moon and solar-geometry tables
    beyond the mission's cumulative absolute upper time bound.

    Prefer ``perturbations=Perturbations(...)`` for force selection. When
    supplied, that object replaces all top-level ``j2``, ``moon``, ``sun``,
    ``srp``, ``drag``, and ``third_bodies`` flags; the two interfaces do not
    merge. Without it, the top-level flags provide the same convenience
    configuration. Within ``Perturbations``, body flags and ``third_bodies``
    are combined and deduplicated.
    """

    mu_m3ps2: float = 3.986004418e14
    central_body_radius_m: float = 6_378_136.3
    j2_coefficient: float = 1.08262668e-3
    third_body_table_step_s: float = 3600.0
    third_body_table_margin_s: float = 86400.0
    third_bodies: tuple[str, ...] = ()
    j2: bool = False
    moon: bool = False
    sun: bool = False
    srp: bool = False
    drag: bool = False
    perturbations: Perturbations | None = None
    central_body: CelestialBody | str | None = None
    model: DynamicsModel | CR3BPSystem | ClohessyWiltshire | NonlinearRelative | None = None
    frame: CoordinateFrame = EARTH_INERTIAL
    scaling: SolverScaling | None = None
    cr3bp_dimensional: bool = True
    info: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.model is not None:
            from .cislunar import CR3BPSystem
            from .dynamics import DynamicsModel
            from .relative import ClohessyWiltshire, NonlinearRelative

            if not isinstance(
                self.model, (DynamicsModel, CR3BPSystem, ClohessyWiltshire, NonlinearRelative)
            ):
                raise ValueError(f"Unsupported dynamics model {type(self.model).__name__}")
            self.frame = self.model.frame
            if self.scaling is None:
                self.scaling = self.model.scaling
        if self.central_body is not None:
            body = resolve_body(self.central_body)
            self.central_body = body
            self.mu_m3ps2 = body.mu_m3ps2
            self.central_body_radius_m = body.mean_radius_m
            self.j2_coefficient = body.j2_coefficient
            if self.model is None and self.frame.origin != body.name:
                self.frame = body.inertial_frame()
        gravity = getattr(self.active_perturbations(), "spherical_harmonics", None)
        if gravity is not None:
            self.mu_m3ps2 = gravity.resolve_mu(self.mu_m3ps2)

    @classmethod
    def for_body(cls, body: CelestialBody | str, **kwargs: Any) -> Dynamics:
        """Create dynamics from a built-in or custom central body.

        Body constants intentionally override raw ``mu_m3ps2``, radius, and J2
        keyword values so a named body cannot silently become inconsistent.
        """
        resolved = resolve_body(body)
        return cls(central_body=resolved, **kwargs)

    @classmethod
    def cwh(
        cls,
        *,
        chief_orbit_radius_m: float,
        central_body: CelestialBody | str = "earth",
        chief_name: str = "chief",
        reference_length_m: float = 1_000.0,
        chief_initial_state_eci: BoundaryState | None = None,
        **kwargs: Any,
    ) -> Dynamics:
        """Create circular-chief Clohessy-Wiltshire relative dynamics."""
        from .relative import ClohessyWiltshire

        body = resolve_body(central_body)
        model = ClohessyWiltshire.from_circular_orbit(
            chief_orbit_radius_m,
            body=body,
            chief_name=chief_name,
            reference_length_m=reference_length_m,
            chief_initial_state_eci=chief_initial_state_eci,
        )
        dynamics = cls(central_body=body, model=model, **kwargs)
        if dynamics.has_perturbations():
            raise ValueError(
                "Dynamics.cwh is an unforced linear model. Use "
                "Dynamics.relative(...) for exact nonlinear relative motion "
                "with perturbations."
            )
        return dynamics

    @classmethod
    def relative(
        cls,
        *,
        chief_initial_state_eci: BoundaryState,
        central_body: CelestialBody | str = "earth",
        chief_name: str = "chief",
        chief_spacecraft: Spacecraft | None = None,
        reference_length_m: float = 1_000.0,
        propagation_mode: str = "coupled_eci",
        **kwargs: Any,
    ) -> Dynamics:
        """Create nonlinear or relative-element dynamics.

        Args:
            chief_initial_state_eci: Absolute chief state defining the RIC frame.
            central_body: Central body name or object.
            chief_name: Name used for the returned chief-centered frame.
            chief_spacecraft: Optional chief mass and cannonball properties.
                Omit it to model a gravity-only chief while drag or SRP acts
                on the phase spacecraft (the deputy).
            reference_length_m: Characteristic relative distance for scaling.
            propagation_mode: One of ``"coupled_eci"`` (default),
                ``"coupled_ric"``, ``"nonlinear_ric"``, ``"damico"``, or
                ``"classical_elements"``. Select ``"coupled_eci"`` for J2,
                third-body perturbations, or finite-thrust relative phases.
            **kwargs: Additional :class:`Dynamics` configuration.

        Returns:
            A dynamics configuration whose public reporting frame is RIC.
        """
        from .relative import NonlinearRelative

        body = resolve_body(central_body)
        model = NonlinearRelative(
            chief_initial_state_eci=chief_initial_state_eci,
            central_body=body,
            chief_name=chief_name,
            chief_spacecraft=chief_spacecraft,
            reference_length_m=reference_length_m,
            propagation_mode=propagation_mode,
        )
        return cls(central_body=body, model=model, **kwargs)

    @classmethod
    def cr3bp(
        cls,
        *,
        primary: CelestialBody | str = "earth",
        secondary: CelestialBody | str = "moon",
        separation_m: float = 384_400_000.0,
        dimensional: bool = True,
        **kwargs: Any,
    ) -> Dynamics:
        """Create barycentric-synodic CR3BP dynamics.

        Args:
            primary: More massive body or catalog name.
            secondary: Less massive body or catalog name.
            separation_m: Constant circular body separation.
            dimensional: Use SI states and seconds when true. Set false to
                solve directly with canonical CR3BP states and time units.
            **kwargs: Additional :class:`Dynamics` metadata. Perturbations are
                not supported by this first-order CR3BP model.

        Returns:
            Dynamics configured for the selected CR3BP units and a synodic frame.
        """
        from .cislunar import CR3BPSystem

        model = CR3BPSystem(
            primary=primary,
            secondary=secondary,
            separation_m=separation_m,
        )
        if not dimensional and "scaling" not in kwargs:
            kwargs["scaling"] = SolverScaling(
                length_m=1.0,
                velocity_mps=1.0,
                time_s=1.0,
            )
        dynamics = cls(
            model=model,
            cr3bp_dimensional=bool(dimensional),
            **kwargs,
        )
        if dynamics.has_perturbations():
            raise ValueError(
                "Dynamics.cr3bp is the unperturbed circular restricted "
                "three-body model and cannot include additional perturbations."
            )
        return dynamics

    def has_perturbations(self) -> bool:
        """Check the resolved force selection, including older configs without a gravity field."""
        forces = self.active_perturbations()
        return (
            forces.j2
            or getattr(forces, "spherical_harmonics", None) is not None
            or forces.drag
            or forces.srp
            or bool(forces.active_third_bodies())
        )

    def active_perturbations(self) -> Perturbations:
        """Return the explicit config, or build one from the top-level flags.

        Even an empty explicit ``Perturbations()`` overrides every top-level
        flag. This method does not merge the two configuration styles.
        """
        if self.perturbations is not None:
            return self.perturbations
        return Perturbations(
            j2=bool(self.j2),
            moon=bool(self.moon),
            sun=bool(self.sun),
            srp=bool(self.srp),
            drag=bool(self.drag),
            third_bodies=tuple(str(body) for body in self.third_bodies),
        )


@dataclass(slots=True)
class SolveConfig:
    """Runner behavior settings."""

    max_attempts: int = 3
    raise_on_fail: bool = True
    verbose: bool = True


@dataclass(slots=True)
class Stage:
    """A single continuation stage (minimal in v0.x)."""

    name: str
    nsegs_scale: float | None = None
    tighten_bounds: bool = False


@dataclass(slots=True)
class RunPlan:
    """Continuation / crawl-walk-run plan."""

    stages: Sequence[Stage] = ()

    @staticmethod
    def default() -> RunPlan:
        """Return an empty continuation plan."""
        return RunPlan(stages=())


@dataclass(slots=True)
class RetryPolicy:
    """Retry behavior when a solve fails."""

    enabled: bool = True
    max_retries: int = 2

    @staticmethod
    def default() -> RetryPolicy:
        """Return the default enabled retry policy."""
        return RetryPolicy(enabled=True, max_retries=2)
