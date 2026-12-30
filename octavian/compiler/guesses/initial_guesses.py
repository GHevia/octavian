"""Select seeds for the mission, then fill any unseeded coast chains in order."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from ...astro.kepler import kepler_dense_guess
from ...astro.types import as_vec3
from ...dynamics import propulsion, selection
from ...guesses import LowThrustQLawGuess, LowThrustSpiralGuess, TrajectoryGuess
from ...phase import Phase
from .. import constraints
from ..resolution import ResolvedMission
from . import inertial
from .burn import burn_coast_burn_guesses, low_thrust_guess
from .cr3bp import build_cr3bp_guesses
from .relative import build_relative_guesses

GuessInfo = dict[int, dict[str, float | int | bool | str]]
GuessRows = dict[int, list[np.ndarray]]


@dataclass(slots=True)
class PhaseGuesses:
    """Per-phase seed rows and the diagnostics that describe their origin."""

    rows: GuessRows = field(default_factory=dict)
    info: GuessInfo = field(default_factory=dict)


def initial_guesses(context: ResolvedMission, *, tf_guess_s: float | None = None) -> PhaseGuesses:
    """Prefer explicit histories. A complete set skips all numerical seed searches."""
    explicit_rows, explicit_info = explicit_trajectory_guesses(
        context.mission.phases, context=context
    )
    if len(explicit_rows) == len(context.mission.phases):
        return PhaseGuesses(explicit_rows, explicit_info)

    guesses = _automatic_guesses(context, tf_guess_s=tf_guess_s)
    guesses.rows.update(explicit_rows)
    guesses.info.update(explicit_info)
    return guesses


def _automatic_guesses(
    context: ResolvedMission, *, tf_guess_s: float | None = None
) -> PhaseGuesses:
    """Choose a specialized seed when the model and phase sequence allow it."""
    mission = context.mission
    phases = mission.phases
    bounds = context.abs_bounds
    transfer_segments = mission.mesh_nsegs_transfer
    coast_segments = mission.mesh_nsegs_precoast

    if context.cr3bp_system is not None:
        rows, info = build_cr3bp_guesses(
            phases,
            abs_bounds=bounds,
            nsegs_first=transfer_segments,
            nsegs_later=transfer_segments,
            system=context.cr3bp_system,
            dimensional=context.cr3bp_dimensional,
        )
        return PhaseGuesses(rows, info)
    if context.is_relative:
        rows, info = build_relative_guesses(
            phases,
            abs_bounds=bounds,
            nsegs_first=coast_segments,
            nsegs_later=transfer_segments,
            samples=mission.lambert_grid_size,
            solar_direction_tables=context.solar_direction_tables,
        )
        return PhaseGuesses(rows, info)
    if len(phases) == 1:
        if propulsion.powered_phase_kind(phases[0]) == "low_thrust":
            seed, details = low_thrust_guess(
                phases[0],
                mu=context.mu_m3ps2,
                tf_bounds=bounds[0] or (86400.0, 30 * 86400.0),
                nsegs=transfer_segments,
            )
        else:
            seed, details = inertial.terminal_position_guess(
                phases[0],
                mu=context.mu_m3ps2,
                tf_bounds=bounds[0] or (600.0, 7200.0),
                nsegs=transfer_segments,
                lambert_grid_size=mission.lambert_grid_size,
                nrevs_to_try=mission.nrevs_to_try,
                tf_guess_s=tf_guess_s,
            )
        return PhaseGuesses({0: seed}, {0: details})
    if len(phases) == 3 and any(p.dynamics.carries_mass for p in context.phases):
        rows, info = burn_coast_burn_guesses(
            phases,
            mu=context.mu_m3ps2,
            abs_bounds=bounds,
            nsegs_burn=max(4, coast_segments // 2),
            nsegs_coast=transfer_segments,
            lambert_grid_size=mission.lambert_grid_size,
            nrevs_to_try=mission.nrevs_to_try,
        )
        return PhaseGuesses(rows, info)
    if (
        len(phases) == 2
        and phases[0].mode.lower() == "coast"
        and phases[1].previous is not None
        and phases[1].link is not None
        and (phases[1].link.is_impulsive() or phases[1].mode == "rendezvous")
    ):
        guess = inertial.precoast_transfer_guess(
            phases[0],
            phases[1],
            mu=context.mu_m3ps2,
            t1_bounds=bounds[0] or (0.0, 1800.0),
            tf_bounds=bounds[1] or (600.0, 7200.0),
            nsegs0=coast_segments,
            nsegs1=transfer_segments,
            precoast_grid_size=mission.precoast_grid_size,
            limit_precoast_to_one_period=mission.limit_precoast_to_one_period,
            lambert_grid_size=mission.lambert_grid_size,
            nrevs_to_try=mission.nrevs_to_try,
        )
        info: GuessInfo = {}
        if guess.lambert is not None:
            seed = guess.lambert
            info[0] = {
                "seed_precoast_s": guess.departure_s,
                "seed_dt_s": seed.tof_s,
                "precoast_seed_score_mps": seed.total_dv_mps,
                "seed_longway": seed.longway,
                "seed_nrev": seed.nrev,
                "seed_rightbranch": seed.rightbranch,
                "seed_total_dv_mps": seed.total_dv_mps,
            }
        return PhaseGuesses({0: guess.coast, 1: guess.transfer}, info)
    # The general case depends on the preceding phase's terminal state.
    return PhaseGuesses()


def explicit_trajectory_guesses(
    phases: Sequence[Phase],
    *,
    context: ResolvedMission | None = None,
) -> tuple[
    dict[int, list[np.ndarray]],
    dict[int, dict[str, float | int | bool | str]],
]:
    """Return validated user-supplied dense phase guesses."""
    guesses: dict[int, list[np.ndarray]] = {}
    info: dict[int, dict[str, float | int | bool | str]] = {}
    for index, phase in enumerate(phases):
        config = phase.initial_guess
        if config is None or isinstance(config, (LowThrustSpiralGuess, LowThrustQLawGuess)):
            continue
        if not isinstance(config, TrajectoryGuess):
            raise TypeError(
                "Phase.initial_guess must be created with "
                "guesses.trajectory(...), guesses.low_thrust_spiral(...), or guesses.low_thrust_qlaw(...)."
            )
        rows = np.asarray(config.rows, dtype=float)
        if config.time_column != 6:
            if context is not None:
                layout = context.phases[index].layout
            else:
                layout = selection.layout_for_phase(
                    phase, carries_mass=index in propulsion.mass_state_phase_indices(phases)
                )
            if (
                config.time_column != layout.time_column
                or rows.shape[1] != layout.state_dim + 1 + layout.control_dim
            ):
                raise ValueError(
                    f"Explicit trajectory for phase {phase.name!r} must match "
                    f"the {layout.name} state/time/control layout."
                )
        guesses[index] = [row.copy() for row in rows]
        info[index] = {
            "guess_kind": "explicit_trajectory",
            "seed_duration": float(rows[-1, config.time_column] - rows[0, config.time_column]),
            "seed_samples": int(len(rows)),
        }
    return guesses, info


def fill_missing_guess(
    context: ResolvedMission,
    guesses: PhaseGuesses,
    index: int,
    previous_end: np.ndarray | None,
    impulse_targets: dict[int, np.ndarray],
) -> None:
    """Seed a continuous chain, a single Lambert arc, or a Kepler fallback."""
    mission = context.mission
    phase = mission.phases[index]
    if previous_end is None:
        initial = phase.initial_state or constraints.boundary_state(phase, "Front")
        if initial is None:
            raise ValueError("First phase must have an initial_state or State constraint at Front.")
        start_time = 0.0
        position = as_vec3(initial.r_m)
        velocity = as_vec3(initial.v_mps)
    else:
        start_time = float(previous_end[6])
        position = as_vec3(previous_end[:3])
        velocity = as_vec3(previous_end[3:6])

    rows, info = inertial.continuous_chain_guesses(
        phases=context.mission.phases,
        start_idx=index,
        abs_bounds=context.abs_bounds,
        t_start=start_time,
        r_start_m=position,
        v_start_mps=velocity,
        mu_m3ps2=context.mu_m3ps2,
        nsegs0=mission.mesh_nsegs_precoast,
        nsegs1=mission.mesh_nsegs_transfer,
        lambert_grid_size=mission.lambert_grid_size,
        nrevs_to_try=mission.nrevs_to_try,
    )
    if rows:
        for phase_index, seed in rows.items():
            if phase_index not in guesses.rows:
                guesses.rows[phase_index] = seed
                guesses.info[phase_index] = info[phase_index]
        return

    segments = mission.mesh_nsegs_precoast if index == 0 else mission.mesh_nsegs_transfer
    departure = impulse_targets.get(index, velocity)
    lambert = inertial.lambert_phase_guess(
        phase=phase,
        phase_idx=index,
        phases=context.mission.phases,
        abs_bounds=context.abs_bounds,
        t_start=start_time,
        r_start_m=position,
        v_start_mps=departure,
        mu_m3ps2=context.mu_m3ps2,
        nsegs=segments,
        lambert_grid_size=mission.lambert_grid_size,
        nrevs_to_try=mission.nrevs_to_try,
    )
    if lambert is not None:
        guesses.rows[index], guesses.info[index] = lambert
        return

    end_time = inertial.fallback_end_time(
        phase=phase,
        bounds_abs=context.abs_bounds[index],
        t_start=start_time,
        r_start_m=position,
        v_start_mps=velocity,
        mu_m3ps2=context.mu_m3ps2,
    )
    guesses.rows[index] = kepler_dense_guess(
        r0_m=position,
        v0_mps=departure,
        t0_s=start_time,
        tf_s=end_time,
        npts=segments + 1,
        mu_m3ps2=context.mu_m3ps2,
    )
