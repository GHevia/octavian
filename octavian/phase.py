"""Phase definitions for mission composition."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from .constraints import Constraint
from .constraints.targets import merge_boundary_targets
from .control import ThrustControl
from .events import BoundaryEvent, normalize_boundary
from .guesses import LowThrustQLawGuess, LowThrustSpiralGuess, TrajectoryGuess
from .links import Link
from .links import continuous as continuous_link
from .links import impulsive as impulsive_link
from .models import Dynamics
from .spacecraft import Spacecraft
from .specs import BoundaryState
from .variables import ImpulsiveDeltaV, Variable


@dataclass(slots=True)
class Phase:
    """One dynamics segment in a composable mission.

    ``initial_state`` and ``final_state`` are seed anchors unless matching
    constraints are declared; this distinction permits free-time and partial
    terminal targets. Relative-element phases may therefore keep convenient
    RIC seed anchors while applying native ROE constraints.

    Args:
        name: Human-readable phase identifier.
        mode: Coast, relative-coast, or powered phase semantics.
        spacecraft: Vehicle configuration or registry name.
        dynamics: Translational dynamics configuration.
        initial_state: Optional Cartesian state used to seed the phase.
        final_state: Optional Cartesian state used to seed the phase.
        epoch: Optional phase metadata. Use Mission.initial_epoch for ephemeris timing.
        constraints: Boundary, path, geometry, and element constraints.
        events: Events applied at phase boundaries.
        variables: Solver choices such as an impulsive velocity change.
        previous: Preceding phase from which omitted spacecraft and dynamics are inherited.
        link: Continuity or impulse rule at the boundary with the preceding phase.
        tof_bounds_s: Lower and upper phase-end time or duration.
        tof_is_relative: Interpret the bounds as a duration when true. By default
            they bound the phase end time measured from mission start.
        info: Phase metadata, including the thruster name under the key "thruster".
        minimum_duration_s: Positive duration floor used by seeding and optimization.
        initial_guess: Optional spiral/Q-law guess configuration or an
            explicit dense history from ``guesses.trajectory(...)``.
        thrust_control: Optional finite-thrust direction or kinematic-attitude
            representation. Linked phases inherit the previous declaration.
    """

    name: str = "phase"
    mode: str = "coast"
    spacecraft: Spacecraft | str | None = None
    dynamics: Dynamics | None = None

    initial_state: BoundaryState | None = None
    final_state: BoundaryState | None = None

    epoch: str | None = None

    constraints: list[Constraint] = field(default_factory=list)
    events: list[BoundaryEvent] = field(default_factory=list)
    variables: list[Variable] = field(default_factory=list)

    previous: Phase | None = None
    link: Link | None = None

    tof_bounds_s: tuple[float, float] | None = None
    tof_is_relative: bool = False
    info: dict[str, Any] = field(default_factory=dict)
    initial_guess: LowThrustQLawGuess | LowThrustSpiralGuess | TrajectoryGuess | None = None
    thrust_control: ThrustControl | None = None
    minimum_duration_s: float = 0.1

    def with_defaults(self, previous: Phase | None) -> Phase:
        """Return a per-solve copy linked to its already resolved predecessor."""
        phase = replace(
            self,
            previous=previous,
            constraints=merge_boundary_targets(self.constraints),
            events=list(self.events),
            variables=list(self.variables),
            info=self.info.copy(),
        )
        phase.inherit_defaults()
        phase._validate_fields()
        return phase

    def inherit_defaults(self) -> None:
        """Inherit spacecraft, dynamics, and default link from the previous phase."""
        if self.previous is None:
            return

        if self.spacecraft is None:
            self.spacecraft = self.previous.spacecraft
        if self.dynamics is None:
            self.dynamics = self.previous.dynamics
        if self.thrust_control is None:
            self.thrust_control = self.previous.thrust_control

        if self.link is None:
            normalized_mode = (self.mode or "").lower()
            self.link = (
                impulsive_link()
                if normalized_mode in ("rendezvous", "transfer")
                else continuous_link()
            )

    def has_impulse(self, where: str) -> bool:
        """Return whether the phase declares an impulse at a boundary.

        Args:
            where: Boundary name such as ``"Front"`` or ``"Back"``.

        Returns:
            ``True`` if the phase has an impulse event or decision variable there.
        """
        boundary = normalize_boundary(where)
        for variable in self.variables:
            if isinstance(variable, ImpulsiveDeltaV) and variable.where == boundary:
                return True
        return any(event.kind == "impulse" and event.where == boundary for event in self.events)

    def validate(self) -> None:
        """Validate that the phase has the required data to solve.

        Raises:
            ValueError: If the phase is missing dynamics, spacecraft, or valid
                time-of-flight bounds.
        """
        self.with_defaults(self.previous)

    def _validate_fields(self) -> None:
        if self.dynamics is None:
            raise ValueError(f"Phase {self.name!r} is missing dynamics.")
        if self.spacecraft is None:
            raise ValueError(f"Phase {self.name!r} is missing spacecraft.")
        if not np.isfinite(self.minimum_duration_s) or self.minimum_duration_s <= 0:
            raise ValueError(f"Phase {self.name!r} minimum_duration_s must be finite and positive.")
        if self.tof_bounds_s is not None:
            t_min_s, t_max_s = map(float, self.tof_bounds_s)
            if not (t_max_s > t_min_s >= 0.0):
                raise ValueError(f"Phase {self.name!r} has invalid tof_bounds_s.")


def state(r_m: Sequence[float], v_mps: Sequence[float]) -> BoundaryState:
    """Create a boundary state from position and velocity vectors.

    Args:
        r_m: Position vector in meters.
        v_mps: Velocity vector in meters per second.

    Returns:
        A boundary-state object with reshaped ``(3,)`` vectors.
    """
    return BoundaryState(
        np.asarray(r_m, dtype=float).reshape(3),
        np.asarray(v_mps, dtype=float).reshape(3),
    )
