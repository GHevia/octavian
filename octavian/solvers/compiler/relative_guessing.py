"""Build CWH seeds for relative phase chains and screen relative geometry."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ...phase import Phase
from ...relative import (
    CWHRendezvousSeed,
    cwh_dense_guess,
    select_cwh_rendezvous_seed,
)
from ...specs import BoundaryState
from .. import constraint_compiler
from . import (
    phase_compiler,
    relative_constraint_compiler,
)


def _build_guess_single_phase_cwh(
    phase: Phase,
    *,
    tf_bounds: tuple[float, float],
    nsegs: int,
    samples: int,
    solar_direction_table=None,
    t_start_s: float = 0.0,
    initial_state_override=None,
    final_state_override=None,
) -> tuple[list[np.ndarray], dict[str, float | int | str]]:
    """Build an analytic position-targeted CWH seed for one relative phase.

    ``tf_bounds`` contains absolute phase-end times. ``t_start_s`` allows the
    same builder to seed later phases in a continuous relative-motion chain.
    Optional state overrides carry the preceding phase's terminal guess into
    the next phase without mutating the user declarations.
    """
    model = phase_compiler.cwh_model(phase) or phase_compiler.nonlinear_relative_model(phase)
    if model is None:
        raise TypeError("Relative guess construction requires relative dynamics")
    initial_state = (
        initial_state_override
        or phase.initial_state
        or constraint_compiler.state_boundary_value(
            constraint_compiler.get_state_constraint(phase, "Front")
        )
    )
    final_state = (
        final_state_override
        or phase.final_state
        or constraint_compiler.state_boundary_value(
            constraint_compiler.get_state_constraint(phase, "Back")
        )
    )
    if initial_state is None or final_state is None:
        raise ValueError(
            "A CWH rendezvous phase requires initial and final State values for guess generation."
        )
    duration_bounds = (
        max(float(tf_bounds[0]) - float(t_start_s), 0.1),
        float(tf_bounds[1]) - float(t_start_s),
    )
    if duration_bounds[1] <= duration_bounds[0]:
        raise ValueError(
            f"Relative phase {phase.name!r} has no positive duration inside its time bounds"
        )
    geometry_constraints = relative_constraint_compiler.relative_geometry_constraints(phase)

    def geometry_is_feasible(candidate: CWHRendezvousSeed) -> bool:
        """Return whether a CWH seed satisfies declared relative geometry."""
        if not geometry_constraints:
            return True
        candidate_guess = cwh_dense_guess(
            initial_state.r_m,
            candidate.departure_velocity_mps,
            mean_motion_radps=model.mean_motion_radps,
            t0_s=float(t_start_s),
            tf_s=float(t_start_s) + candidate.tof_s,
            npts=max(int(nsegs) + 1, 61),
        )
        candidate_traj = np.asarray(candidate_guess, dtype=float)
        return all(
            row["satisfied"]
            for constraint in geometry_constraints
            for row in relative_constraint_compiler.relative_constraint_report_rows(
                phase_name=phase.name,
                constraint=constraint,
                phase_traj=candidate_traj,
                solar_direction_at=(
                    solar_direction_table.at if solar_direction_table is not None else None
                ),
            )
        )

    seed = select_cwh_rendezvous_seed(
        initial_state,
        final_state,
        mean_motion_radps=model.mean_motion_radps,
        tof_bounds_s=duration_bounds,
        samples=samples,
        candidate_filter=geometry_is_feasible if geometry_constraints else None,
    )
    guess = cwh_dense_guess(
        initial_state.r_m,
        seed.departure_velocity_mps,
        mean_motion_radps=model.mean_motion_radps,
        t0_s=float(t_start_s),
        tf_s=float(t_start_s) + seed.tof_s,
        npts=int(nsegs) + 1,
    )
    return guess, {
        "guess_kind": (
            "cwh_position_targeted"
            if phase_compiler.cwh_model(phase) is not None
            else "cwh_seed_for_nonlinear_relative"
        ),
        "seed_tof_s": seed.tof_s,
        "seed_total_dv_mps": seed.total_dv_mps,
        "seed_samples": int(samples),
        "seed_geometry_feasible": bool(geometry_is_feasible(seed)),
    }


def build_relative_guesses(
    phases: Sequence[Phase],
    *,
    abs_bounds: Sequence[tuple[float, float] | None],
    nsegs_first: int,
    nsegs_later: int,
    samples: int,
    solar_direction_tables: dict[int, object],
) -> tuple[
    dict[int, list[np.ndarray]],
    dict[int, dict[str, float | int | bool | str]],
]:
    """Build sequential public RIC guesses for a relative phase chain.

    Targeted segments use the analytic CWH rendezvous seed. Segments without a
    terminal anchor are genuine coasts initialized by direct CWH propagation
    from the previous segment. CWH is used only for initialization; every
    phase is still compiled with its declared exact or reduced-order dynamics.
    """
    guesses: dict[int, list[np.ndarray]] = {}
    info: dict[int, dict[str, float | int | bool | str]] = {}
    previous_terminal = None
    previous_time_s = 0.0

    for index, phase in enumerate(phases):
        model = phase_compiler.cwh_model(phase) or phase_compiler.nonlinear_relative_model(phase)
        if model is None:
            raise TypeError("Every phase in a relative chain requires relative dynamics")
        front_constraint = constraint_compiler.state_boundary_value(
            constraint_compiler.get_state_constraint(phase, "Front")
        )
        initial_state = front_constraint or phase.initial_state or previous_terminal
        if initial_state is None:
            raise ValueError(
                f"Relative phase {phase.name!r} needs an initial state or a linked predecessor"
            )
        final_state = phase.final_state or constraint_compiler.state_boundary_value(
            constraint_compiler.get_state_constraint(phase, "Back")
        )
        bounds = abs_bounds[index] or (
            previous_time_s + 600.0,
            previous_time_s + 7_200.0,
        )
        nsegs = int(nsegs_first if index == 0 else nsegs_later)

        if final_state is not None:
            phase_guess, phase_info = _build_guess_single_phase_cwh(
                phase,
                tf_bounds=bounds,
                nsegs=nsegs,
                samples=samples,
                solar_direction_table=solar_direction_tables.get(index),
                t_start_s=previous_time_s,
                initial_state_override=initial_state,
                final_state_override=final_state,
            )
        else:
            minimum_end_s = max(float(bounds[0]), previous_time_s + 0.1)
            maximum_end_s = float(bounds[1])
            if maximum_end_s <= minimum_end_s:
                raise ValueError(
                    f"Relative coast phase {phase.name!r} has invalid absolute time bounds"
                )
            end_time_s = 0.5 * (minimum_end_s + maximum_end_s)
            phase_guess = cwh_dense_guess(
                initial_state.r_m,
                initial_state.v_mps,
                mean_motion_radps=model.mean_motion_radps,
                t0_s=previous_time_s,
                tf_s=end_time_s,
                npts=nsegs + 1,
            )
            phase_info = {
                "guess_kind": "cwh_coast",
                "seed_tof_s": end_time_s - previous_time_s,
                "seed_samples": nsegs + 1,
            }

        guesses[index] = phase_guess
        info[index] = phase_info
        terminal_row = np.asarray(phase_guess[-1], dtype=float)
        previous_terminal = BoundaryState(
            terminal_row[0:3],
            terminal_row[3:6],
        )
        previous_time_s = float(terminal_row[6])

    return guesses, info
