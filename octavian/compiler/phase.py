"""Compile resolved phases in mission order, including optional terminal shells."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from .._asset import Tmodes
from ..astro.kepler import kepler_dense_guess
from ..astro.types import as_vec3
from ..coordinates import (
    CLASSICAL_RELATIVE_ELEMENTS,
    COUPLED_RELATIVE_ECI,
    DAMICO_RELATIVE_ELEMENTS,
    StateLayout,
)
from ..dynamics.propulsion import (
    is_powered_phase,
    thrust_control_for_phase,
)
from ..guesses import TrajectoryGuess
from ..phase import Phase
from . import constraints
from .boundaries import guess_velocity_target
from .guesses.inertial import front_impulse_velocity_targets
from .guesses.initial_guesses import PhaseGuesses, fill_missing_guess
from .guesses.rows import prepare_phase_guess
from .resolution import ResolvedMission, ResolvedPhase, resolve_phase


@dataclass(slots=True)
class CompiledPhase:
    """An ASSET phase with its ODE and the resolved inputs that produced it."""

    resolved: ResolvedPhase
    asset_phase: Any
    ode: Any
    constraint_override: Phase | None = None
    enable_adaptive_mesh: bool = True

    @property
    def phase(self) -> Phase:
        return self.resolved.phase

    @property
    def layout(self) -> StateLayout:
        return self.resolved.layout

    @property
    def is_powered(self) -> bool:
        return self.resolved.powered_kind is not None


def apply_control_constraints(
    asset_phase: Any,
    phase: Phase,
    layout: StateLayout,
    *,
    fix_initial_attitude: bool,
) -> None:
    """Apply throttle, Euler-angle, and kinematic slew-rate bounds."""
    control = thrust_control_for_phase(phase)
    if is_powered_phase(phase):
        if control.representation == "vector":
            asset_phase.addUpperNormBound("Path", "U", 1.0)
        else:
            asset_phase.addLUVarBound("Path", "Throttle", 0.0, 1.0)

    if not control.carries_attitude:
        return
    if fix_initial_attitude:
        asset_phase.addBoundaryValue(
            "Front",
            ["Attitude"],
            np.asarray(control.initial_angles_rad, dtype=float),
        )
    asset_phase.addUpperSquaredNormBound(
        "Path",
        "SlewControl",
        1.0,
    )
    for group, bounds in (
        ("Yaw", control.yaw_bounds_rad),
        ("Pitch", control.pitch_bounds_rad),
        ("Roll", control.roll_bounds_rad),
    ):
        asset_phase.addLUVarBound("Path", group, float(bounds[0]), float(bounds[1]))


def trajectory_rvt(raw_traj: np.ndarray, layout: StateLayout | int) -> np.ndarray:
    """Return the public ``[R, V, t]`` view of an ASSET trajectory."""
    raw = np.asarray(raw_traj, dtype=float)
    if isinstance(layout, StateLayout):
        if layout in {
            COUPLED_RELATIVE_ECI,
            DAMICO_RELATIVE_ELEMENTS,
            CLASSICAL_RELATIVE_ELEMENTS,
        }:
            raise ValueError("This relative trajectory requires phase-aware RIC conversion")
        columns = layout.public_rvt_columns()
        time_column = layout.time_column
    else:
        time_column = int(layout)
        columns = (0, 1, 2, 3, 4, 5, time_column)
    if raw.shape[1] <= time_column:
        raise ValueError("ASSET trajectory is missing the phase time column.")
    return raw[:, columns]


def build_phases(
    context: ResolvedMission,
    guesses: PhaseGuesses,
) -> list[CompiledPhase]:
    """Use a single construction path for automatic and user-supplied histories."""
    mission = context.mission
    phases = mission.phases
    impulse_targets = front_impulse_velocity_targets(context.phases)
    built: list[CompiledPhase] = []
    for resolved in context.phases:
        index = resolved.index
        phase = resolved.phase
        previous = built[resolved.previous_index] if resolved.previous_index is not None else None
        if index not in guesses.rows:
            previous_end = _terminal_row(previous, guesses) if previous is not None else None
            fill_missing_guess(context, guesses, index, previous_end, impulse_targets)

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
        built.append(compile_phase(resolved, rows, segments, seed_phase=seed_phase))

    shell = constraints.make_terminal_shell(phases[-1])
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
    return trajectory_rvt(last[None, :], build.layout)[0]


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
    build = compile_phase(resolved, rows, 2)
    build.enable_adaptive_mesh = False
    return build


def compile_phase(
    resolved: ResolvedPhase,
    guess: Sequence[np.ndarray],
    nsegs: int,
    *,
    seed_phase: Phase | None = None,
) -> CompiledPhase:
    """Construct exactly one ODE using the validated model and layout."""
    rows, layout, _ = prepare_phase_guess(seed_phase or resolved.phase, guess, resolved=resolved)
    ode = resolved.model.build_ode(resolved.dynamics)
    if ode.XVars() != layout.state_dim or ode.UVars() != layout.control_dim:
        raise ValueError(
            f"ODE dimensions for phase {resolved.phase.name!r} disagree with layout {layout.name!r}."
        )
    asset_phase = ode.phase(Tmodes.LGL3, rows, int(nsegs))
    return CompiledPhase(resolved, asset_phase, ode)
