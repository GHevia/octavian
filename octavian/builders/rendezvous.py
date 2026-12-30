"""Concept-of-operations mission builders."""

from __future__ import annotations

from collections.abc import Sequence

from ..constraints import Constraint, state
from ..constraints.targets import merge_boundary_targets
from ..links import impulsive
from ..mission import Mission
from ..models import Dynamics
from ..phase import Phase
from ..spacecraft import Spacecraft
from ..specs import BoundaryState
from ..variables import ImpulsiveDeltaV


def rendezvous_two_impulse(
    *,
    spacecraft: Spacecraft,
    dynamics: Dynamics,
    initial_state: BoundaryState,
    final_state: BoundaryState,
    tf_bounds_s: tuple[float, float] = (600.0, 7200.0),
    nsegs: int = 60,
    lambert_grid_size: int = 60,
    nrevs_to_try: tuple[int, ...] = (0, 1),
    w_time: float = 0.0,
    name: str = "Two-impulse rendezvous",
    constraints: Sequence[Constraint] | None = None,
) -> Mission:
    """Build a single-phase impulsive rendezvous mission.

    Args:
        spacecraft: Spacecraft used by the mission.
        dynamics: Dynamics model applied to the phase.
        initial_state: Initial state fixed at the front boundary.
        final_state: Final state target applied at the back boundary.
        tf_bounds_s: Bounds on total transfer time in seconds.
        nsegs: Number of transfer mesh segments.
        lambert_grid_size: Number of Lambert seed samples.
        nrevs_to_try: Revolution counts included in the Lambert seed search.
        w_time: Weight on final time in the objective.
        name: Human-readable mission name.
        constraints: Additional constraints for the rendezvous phase.

    Returns:
        A mission configured for the built-in two-impulse rendezvous solver.
    """
    # ASSET's sparse ordering is sensitive to grouping position and time.
    start = state(initial_state, where="Front", groups=("R", "V", "t"))
    end = state(final_state, where="Back")
    rendezvous_phase = Phase(
        name="rendezvous",
        mode="rendezvous",
        spacecraft=spacecraft,
        dynamics=dynamics,
        initial_state=initial_state,
        final_state=final_state,
        tof_bounds_s=tf_bounds_s,
        constraints=merge_boundary_targets([start, end, *(constraints or [])]),
        variables=[ImpulsiveDeltaV(where="Front"), ImpulsiveDeltaV(where="Back")],
    )

    return Mission(
        phases=[rendezvous_phase],
        name=name,
        mesh_nsegs_transfer=int(nsegs),
        lambert_grid_size=int(lambert_grid_size),
        nrevs_to_try=tuple(int(revolution_count) for revolution_count in nrevs_to_try),
        w_time=float(w_time),
    )


def rendezvous_precoast_then_transfer(
    *,
    spacecraft: Spacecraft,
    dynamics: Dynamics,
    initial_state: BoundaryState,
    final_state: BoundaryState,
    t1_bounds_s: tuple[float, float] = (0.0, 1800.0),
    tf_bounds_s: tuple[float, float] = (600.0, 7200.0),
    nsegs_precoast: int = 30,
    nsegs_transfer: int = 60,
    precoast_grid_size: int = 10,
    limit_precoast_to_one_period: bool = True,
    lambert_grid_size: int = 60,
    nrevs_to_try: tuple[int, ...] = (0, 1),
    w_time: float = 0.0,
    name: str = "Precoast + two-impulse rendezvous",
    constraints_precoast: Sequence[Constraint] | None = None,
    constraints_rendezvous: Sequence[Constraint] | None = None,
) -> Mission:
    """Build a two-phase mission with a precoast before rendezvous.

    Args:
        spacecraft: Spacecraft used by the mission.
        dynamics: Dynamics model shared by both phases.
        initial_state: Initial state fixed at the start of the precoast phase.
        final_state: Final state target applied at the end of the transfer phase.
        t1_bounds_s: Bounds on precoast duration in seconds.
        tf_bounds_s: Bounds on elapsed mission time at rendezvous, including
            the precoast; these are not bounds on transfer duration alone.
        nsegs_precoast: Number of mesh segments for the precoast phase.
        nsegs_transfer: Number of mesh segments for the transfer phase.
        precoast_grid_size: Number of precoast seed candidates to evaluate.
        limit_precoast_to_one_period: Whether to cap the seed sweep to one
            orbital period when the initial orbit period is known.
        lambert_grid_size: Number of Lambert seed samples per candidate.
        nrevs_to_try: Revolution counts included in the Lambert seed search.
        w_time: Weight on final time in the objective.
        name: Human-readable mission name.
        constraints_precoast: Additional constraints for the precoast phase.
        constraints_rendezvous: Additional constraints for the transfer phase.

    Returns:
        A mission with a precoast phase followed by an impulsive rendezvous phase.
    """
    start = state(initial_state, where="Front", groups=("R", "V", "t"))
    end = state(final_state, where="Back")
    precoast_phase = Phase(
        name="precoast",
        mode="coast",
        spacecraft=spacecraft,
        dynamics=dynamics,
        initial_state=initial_state,
        tof_bounds_s=t1_bounds_s,
        minimum_duration_s=0.0001,
        constraints=merge_boundary_targets([start, *(constraints_precoast or [])]),
    )

    transfer_phase = Phase(
        name="rendezvous",
        mode="rendezvous",
        previous=precoast_phase,
        dynamics=dynamics,
        spacecraft=spacecraft,
        final_state=final_state,
        tof_bounds_s=tf_bounds_s,
        link=impulsive(),
        minimum_duration_s=0.0001,
        constraints=merge_boundary_targets([end, *(constraints_rendezvous or [])]),
        variables=[ImpulsiveDeltaV(where="Front"), ImpulsiveDeltaV(where="Back")],
    )

    return Mission(
        phases=[precoast_phase, transfer_phase],
        name=name,
        mesh_nsegs_precoast=int(nsegs_precoast),
        mesh_nsegs_transfer=int(nsegs_transfer),
        precoast_grid_size=int(precoast_grid_size),
        limit_precoast_to_one_period=bool(limit_precoast_to_one_period),
        lambert_grid_size=int(lambert_grid_size),
        nrevs_to_try=tuple(int(revolution_count) for revolution_count in nrevs_to_try),
        w_time=float(w_time),
    )
