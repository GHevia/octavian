"""Map powered phase declarations to low-thrust and burn-coast-burn seeds."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ...astro.kepler import kepler_dense_guess
from ...astro.lambert import select_best_lambert_seed
from ...astro.types import as_vec3
from ...guesses import LowThrustQLawGuess, LowThrustSpiralGuess
from ...phase import Phase
from ...relative.transforms import ric_basis
from .. import constraint_compiler
from . import (
    phase_compiler,
    powered_guessing,
    qlaw_guessing,
)
from .boundary_targets import terminal_target


def low_thrust_guess(
    phase: Phase,
    *,
    mu: float,
    tf_bounds: tuple[float, float],
    nsegs: int,
) -> tuple[list[np.ndarray], dict[str, float | int | bool | str]]:
    """Build a two-body spiral or orbit-targeted Q-law seed."""
    initial_state = phase.initial_state or constraint_compiler.state_boundary_value(
        constraint_compiler.get_state_constraint(phase, "Front")
    )
    if initial_state is None:
        raise ValueError(
            "Low-thrust spiral seeding requires an initial state or Front state constraint."
        )
    terminal = terminal_target(phase)
    if terminal is None:
        raise ValueError(
            "Low-thrust spiral seeding requires final_state or a terminal position anchor."
        )
    target_position, _ = terminal

    config = phase.initial_guess
    if config is None:
        config = LowThrustSpiralGuess()
    if not isinstance(config, (LowThrustSpiralGuess, LowThrustQLawGuess)):
        raise TypeError("A low_thrust phase initial_guess must be a spiral or Q-law declaration.")
    spacecraft = phase.spacecraft
    if isinstance(spacecraft, str) or spacecraft is None:
        raise ValueError("Low-thrust spiral seeding requires a Spacecraft object.")
    thruster = phase_compiler.first_thruster(phase)
    if isinstance(config, LowThrustQLawGuess):
        if phase.final_state is None:
            raise ValueError("Q-law requires final_state defining the full target orbit.")
        control = phase_compiler.thrust_control_for_phase(phase)
        if control.representation != "vector":
            raise ValueError("Q-law seeding currently requires vector thrust control.")
        rows, info = qlaw_guessing.build_low_thrust_qlaw_seed(
            initial_rv=np.hstack([initial_state.r_m, initial_state.v_mps]),
            target_rv=np.hstack([phase.final_state.r_m, phase.final_state.v_mps]),
            mu_m3ps2=mu,
            initial_mass_kg=spacecraft.initial_mass_kg,
            dry_mass_kg=spacecraft.dry_mass_kg,
            thrust_N=thruster.thrust_N,
            isp_s=thruster.isp_s,
            time_bounds_s=tf_bounds,
            npts=int(nsegs) + 1,
            config=config,
        )
        # The vector norm in mass flow is nondifferentiable at zero. Give
        # coast nodes a tiny warm-start vector, without constraining the solve.
        seed_control_floor = 1e-4
        for row in rows:
            if np.linalg.norm(row[8:11]) < seed_control_floor:
                row[8:11] = seed_control_floor * row[3:6] / np.linalg.norm(row[3:6])
        info["seed_optimizer_throttle_floor"] = seed_control_floor
        if control.frame == "ric":
            for row in rows:
                row[8:11] = ric_basis(row[:3], row[3:6]) @ row[8:11]
        return rows, info
    return powered_guessing.build_low_thrust_spiral_seed(
        initial_position_m=initial_state.r_m,
        initial_velocity_mps=initial_state.v_mps,
        target_radius_m=float(np.linalg.norm(target_position)),
        mu_m3ps2=float(mu),
        initial_mass_kg=float(spacecraft.initial_mass_kg),
        dry_mass_kg=float(spacecraft.dry_mass_kg),
        thrust_N=float(thruster.thrust_N),
        isp_s=float(thruster.isp_s),
        time_bounds_s=tf_bounds,
        npts=int(nsegs) + 1,
        config=config,
    )


def _midpoint(bounds: tuple[float, float] | None, fallback: float) -> float:
    """Return the midpoint of finite bounds, or ``fallback`` if bounds are absent."""
    if bounds is None:
        return float(fallback)
    lo, hi = map(float, bounds)
    return 0.5 * (lo + hi)


def _linear_rvt_guess(
    *,
    r0_m: np.ndarray,
    v0_mps: np.ndarray,
    rf_m: np.ndarray,
    vf_mps: np.ndarray,
    t0_s: float,
    tf_s: float,
    npts: int,
) -> list[np.ndarray]:
    """Build a simple Cartesian interpolation guess for short burn arcs."""
    rows: list[np.ndarray] = []
    for frac in np.linspace(0.0, 1.0, max(int(npts), 2)):
        r = (1.0 - frac) * as_vec3(r0_m) + frac * as_vec3(rf_m)
        v = (1.0 - frac) * as_vec3(v0_mps) + frac * as_vec3(vf_mps)
        t = (1.0 - frac) * float(t0_s) + frac * float(tf_s)
        rows.append(np.hstack([r, v, t]))
    return rows


def burn_coast_burn_guesses(
    phases: Sequence[Phase],
    *,
    mu: float,
    abs_bounds: Sequence[tuple[float, float] | None],
    nsegs_burn: int,
    nsegs_coast: int,
    lambert_grid_size: int,
    nrevs_to_try: Sequence[int],
) -> tuple[dict[int, list[np.ndarray]], dict[int, dict[str, float | int | bool | str]]]:
    """Seed powered-coast-powered from an equivalent impulsive transfer.

    The optimizer solves finite thrust controls, but the initial guess is easier
    to construct from an impulsive approximation. This helper estimates
    departure and arrival impulses, converts them into short linear burn arcs,
    propagates the coast between them, and stores per-phase mass guesses in
    ``Phase.info`` for later row augmentation.
    """
    if len(phases) != 3:
        return {}, {}

    burn0, coast, burn1 = phases
    if not (
        phase_compiler.is_powered_phase(burn0)
        and phase_compiler.is_coast_like(coast)
        and phase_compiler.is_powered_phase(burn1)
    ):
        return {}, {}

    x0 = burn0.initial_state or constraint_compiler.state_boundary_value(
        constraint_compiler.get_state_constraint(burn0, "Front")
    )
    terminal = terminal_target(burn1)
    if x0 is None or terminal is None:
        return {}, {}

    rf, vf_target = terminal
    if vf_target is None:
        vf_target = as_vec3(x0.v_mps)

    t1 = _midpoint(abs_bounds[0], 120.0)
    t2_fallback = max(t1 + 600.0, _midpoint(abs_bounds[1], t1 + 3600.0))
    t2 = t2_fallback
    t3 = max(t2 + 120.0, _midpoint(abs_bounds[2], t2 + 120.0))

    coast_bounds = abs_bounds[1]
    if coast_bounds is not None:
        coast_min = max(1.0, float(coast_bounds[0]) - t1)
        coast_max = max(coast_min + 1.0, float(coast_bounds[1]) - t1)
    else:
        coast_min = max(1.0, t2 - t1)
        coast_max = max(coast_min + 1.0, coast_min * 1.25)

    seed_info: dict[str, float | int | bool | str]
    try:
        seed = select_best_lambert_seed(
            r0_m=as_vec3(x0.r_m),
            rf_m=as_vec3(rf),
            v0_mps=as_vec3(x0.v_mps),
            vf_mps=as_vec3(vf_target),
            mu_m3ps2=float(mu),
            tmin_s=float(coast_min),
            tmax_s=float(coast_max),
            n_tofs=int(lambert_grid_size),
            nrevs=tuple(int(n) for n in nrevs_to_try),
        )
        v_depart = as_vec3(seed.v1_mps)
        v_arrive = as_vec3(seed.v2_mps)
        t2 = float(t1 + seed.tof_s)
        seed_info = {
            "guess_kind": "powered_two_impulse_equivalent",
            "seed_tof_s": float(seed.tof_s),
            "seed_longway": bool(seed.longway),
            "seed_nrev": int(seed.nrev),
            "seed_rightbranch": bool(seed.rightbranch),
            "seed_total_dv_mps": float(seed.total_dv_mps),
        }
    except (ValueError, RuntimeError, ArithmeticError):
        v_depart = as_vec3(x0.v_mps)
        v_arrive = as_vec3(vf_target)
        seed_info = {"guess_kind": "powered_linear_fallback"}

    if abs_bounds[2] is not None:
        t3_min, t3_max = map(float, abs_bounds[2])
        t3 = min(max(t3, max(t3_min, t2 + 1.0)), t3_max)

    burn0_guess = _linear_rvt_guess(
        r0_m=as_vec3(x0.r_m),
        v0_mps=as_vec3(x0.v_mps),
        rf_m=as_vec3(x0.r_m),
        vf_mps=v_depart,
        t0_s=0.0,
        tf_s=t1,
        npts=int(nsegs_burn) + 1,
    )
    coast_guess = kepler_dense_guess(
        r0_m=as_vec3(burn0_guess[-1][0:3]),
        v0_mps=v_depart,
        t0_s=t1,
        tf_s=t2,
        npts=int(nsegs_coast) + 1,
        mu_m3ps2=float(mu),
    )
    burn1_guess = _linear_rvt_guess(
        r0_m=as_vec3(coast_guess[-1][0:3]),
        v0_mps=v_arrive,
        rf_m=as_vec3(rf),
        vf_mps=as_vec3(vf_target),
        t0_s=t2,
        tf_s=t3,
        npts=int(nsegs_burn) + 1,
    )

    guesses = {0: burn0_guess, 1: coast_guess, 2: burn1_guess}
    infos = {
        idx: dict(seed_info, guess_phase_index=idx, guess_phase_name=phases[idx].name)
        for idx in guesses
    }
    return guesses, infos
