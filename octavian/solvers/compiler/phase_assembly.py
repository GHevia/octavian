"""Construct the ordered ASSET phase list, including optional post-burn shells."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from ...astro.kepler import kepler_dense_guess
from ...astro.types import as_vec3
from ...guesses import TrajectoryGuess
from ...phase import Phase
from .. import constraint_compiler
from . import phase_compiler
from .boundary_targets import guess_velocity_target
from .inertial_guessing import front_impulse_velocity_targets
from .initial_guesses import PhaseGuesses, fill_missing_guess
from .mission_context import ResolvedMission, resolve_phase
from .phase_compiler import CompiledPhase

if TYPE_CHECKING:  # pragma: no cover
    from ...mission import Mission


def build_phases(
    mission: Mission,
    context: ResolvedMission,
    guesses: PhaseGuesses,
) -> list[CompiledPhase]:
    """Use a single construction path for automatic and user-supplied histories."""
    phases = context.mission.phases
    impulse_targets = front_impulse_velocity_targets(phases)
    built: list[CompiledPhase] = []
    for resolved in context.phases:
        index = resolved.index
        phase = resolved.phase
        previous = built[resolved.previous_index] if resolved.previous_index is not None else None
        if index not in guesses.rows:
            previous_end = _terminal_row(previous, guesses) if previous is not None else None
            fill_missing_guess(mission, context, guesses, index, previous_end, impulse_targets)

        rows = guesses.rows[index]
        segments = len(rows) - 1
        if isinstance(phase.initial_guess, TrajectoryGuess):
            # A dense history can have many collocation samples per segment.
            segments = mission.mesh_nsegs_transfer
            if index == 0 and len(phases) > 1:
                segments = mission.mesh_nsegs_precoast

        seed_phase = None
        if resolved.dynamics.carries_mass and previous is not None:
            seed_phase = _inherit_seed(phase, previous)
        built.append(phase_compiler.compile_phase(resolved, rows, segments, seed_phase=seed_phase))

    shell = constraint_compiler.make_terminal_shell(phases[-1])
    if shell is not None:
        built[-1].constraint_override, shell_phase = shell
        built.append(_terminal_shell(shell_phase, built[-1], guesses, context))
    return built


def _terminal_row(build: CompiledPhase, guesses: PhaseGuesses) -> np.ndarray:
    """Expose the last point as [R, V, t] even when a seed includes mass and controls."""
    rows = guesses.rows[build.resolved.index]
    last = np.asarray(rows[-1], dtype=float)
    if len(last) == 7:
        return last
    return phase_compiler.trajectory_rvt(last[None, :], build.layout)[0]


def _inherit_seed(phase: Phase, previous: CompiledPhase) -> Phase:
    """Keep the previous mass and attitude on a temporary copy for guess shaping."""
    info = phase.info.copy()
    layout = previous.layout
    last = np.asarray(previous.asset_phase.returnTraj()[-1], dtype=float)
    if layout.has_state_group("mass"):
        info["_mass_guess_start_kg"] = float(last[layout.state_indices("mass")[0]])
    if layout.has_state_group("attitude"):
        info["_attitude_guess_start_rad"] = last[list(layout.state_indices("attitude"))].tolist()
    return replace(phase, info=info)


def _terminal_shell(
    shell: Phase,
    previous: CompiledPhase,
    guesses: PhaseGuesses,
    context: ResolvedMission,
) -> CompiledPhase:
    """Seed the short post-impulse phase used for terminal element targets."""
    last = _terminal_row(previous, guesses)
    start = float(last[6])
    velocity = guess_velocity_target(previous.phase, "Back")
    if velocity is None:
        velocity = as_vec3(last[3:6])
    rows = kepler_dense_guess(
        r0_m=as_vec3(last[:3]),
        v0_mps=velocity,
        t0_s=start,
        tf_s=start + 1.0,
        npts=3,
        mu_m3ps2=context.mu_m3ps2,
    )
    resolved = resolve_phase(
        shell,
        index=previous.resolved.index + 1,
        previous_index=previous.resolved.index,
        bounds_s=(start + 0.1, start + 1.0),
        carries_mass=False,
        tables=context.third_body_tables,
    )
    build = phase_compiler.compile_phase(resolved, rows, 2)
    build.enable_adaptive_mesh = False
    return build
