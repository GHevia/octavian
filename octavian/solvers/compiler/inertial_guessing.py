"""Lambert and Kepler seeds for impulsive transfers and continuous coast chains."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ...astro.kepler import (
    estimate_orbital_period_s,
    kepler_dense_guess,
    propagate_cartesian_rv,
)
from ...astro.lambert import select_best_lambert_seed
from ...astro.types import as_vec3
from ...phase import Phase
from .. import constraint_compiler
from . import phase_compiler
from .boundary_targets import guess_velocity_target, terminal_target


def precoast_transfer_guess(
    p0: Phase,
    p1: Phase,
    *,
    mu: float,
    t1_bounds: tuple[float, float],
    tf_bounds: tuple[float, float],
    nsegs0: int,
    nsegs1: int,
    precoast_grid_size: int,
    limit_precoast_to_one_period: bool,
    lambert_grid_size: int,
    nrevs_to_try: Sequence[int],
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Build a Lambert-seeded guess for a precoast plus transfer pair.

    This helper sweeps candidate precoast end times, propagates the initial
    orbit to each candidate, and scores Lambert transfers from that propagated
    state to the terminal position. The specialized work is only for seeding;
    the compiled OCP still uses the generic composable phase/link model. If no
    Lambert candidate is viable, midpoint Kepler guesses are returned so the
    solver can still attempt the problem.
    """
    x0 = p0.initial_state or constraint_compiler.state_boundary_value(
        constraint_compiler.get_state_constraint(p0, "Front")
    )
    if x0 is None:
        raise ValueError("Precoast phase requires an initial state or State constraint at Front.")
    target = terminal_target(p1)
    if target is None:
        raise ValueError(
            "Transfer phase requires a terminal position (State/Position constraint or phase.final_state)."
        )
    rf, vf_target = target
    if vf_target is None:
        vf_target = as_vec3(x0.v_mps)

    t1min, t1max = map(float, t1_bounds)
    tfmin, tfmax = map(float, tf_bounds)

    # candidate t1 times
    n_t1 = max(int(precoast_grid_size), 2)
    t1_candidates = np.linspace(t1min, t1max, n_t1)

    if limit_precoast_to_one_period:
        period_s = estimate_orbital_period_s(x0.r_m, x0.v_mps, mu)
        if period_s is not None and t1max - t1min > 1.5 * period_s:
            t1_candidates = np.linspace(t1min, t1min + period_s, n_t1)

    rv0 = np.hstack([as_vec3(x0.r_m), as_vec3(x0.v_mps)])

    best = None
    for t1_try in t1_candidates:
        try:
            rv1 = propagate_cartesian_rv(rv0, float(t1_try), mu)
        except (ValueError, RuntimeError, ArithmeticError):
            continue

        r1 = rv1[0:3]
        v1_minus = rv1[3:6]

        dtmin = max(1.0, tfmin - float(t1_try))
        dtmax = max(dtmin + 1.0, tfmax - float(t1_try))

        seed = select_best_lambert_seed(
            r0_m=as_vec3(r1),
            rf_m=rf,
            v0_mps=as_vec3(v1_minus),
            vf_mps=vf_target,
            mu_m3ps2=mu,
            tmin_s=float(dtmin),
            tmax_s=float(dtmax),
            n_tofs=int(lambert_grid_size),
            nrevs=tuple(int(n) for n in nrevs_to_try),
        )

        dv1 = as_vec3(seed.v1_mps) - as_vec3(v1_minus)
        dv2 = vf_target - as_vec3(seed.v2_mps)
        score = float(np.linalg.norm(dv1) + np.linalg.norm(dv2))
        if best is None or score < best["score"]:
            best = {"t1": float(t1_try), "rv1": rv1, "seed": seed, "score": score}

    # If all propagations fail, seed both phases at their time midpoints.
    t1_guess = 0.5 * (t1min + t1max) if best is None else float(best["t1"])
    coast = kepler_dense_guess(
        r0_m=as_vec3(x0.r_m),
        v0_mps=as_vec3(x0.v_mps),
        t0_s=0.0,
        tf_s=t1_guess,
        npts=nsegs0 + 1,
        mu_m3ps2=mu,
    )
    if best is None:
        position = coast[-1][:3]
        velocity = coast[-1][3:6]
        end_time = 0.5 * (tfmin + tfmax)
    else:
        position = best["rv1"][:3]
        velocity = best["seed"].v1_mps
        end_time = t1_guess + best["seed"].tof_s
    transfer = kepler_dense_guess(
        r0_m=as_vec3(position),
        v0_mps=as_vec3(velocity),
        t0_s=t1_guess,
        tf_s=end_time,
        npts=nsegs1 + 1,
        mu_m3ps2=mu,
    )
    return coast, transfer


def terminal_position_guess(
    phase: Phase,
    *,
    mu: float,
    tf_bounds: tuple[float, float],
    nsegs: int,
    lambert_grid_size: int,
    nrevs_to_try: Sequence[int],
) -> tuple[list[np.ndarray], dict[str, float | int | bool]]:
    """Build a Lambert-seeded guess for a single transfer phase.

    This mirrors the quick rendezvous solver setup:
    the phase starts from the desired initial velocity, uses a Lambert seed to
    reach the terminal position, and lets boundary delta-v objectives account
    for the impulsive mismatch.
    """
    x0 = phase.initial_state or constraint_compiler.state_boundary_value(
        constraint_compiler.get_state_constraint(phase, "Front")
    )
    if x0 is None:
        raise ValueError(
            "Single-phase Lambert seeding requires an initial state or State constraint at Front."
        )
    target = terminal_target(phase)
    if target is None:
        raise ValueError("Single-phase Lambert seeding requires a terminal position at Back.")
    rf, vf_target = target
    if vf_target is None:
        vf_target = as_vec3(x0.v_mps)

    tfmin, tfmax = map(float, tf_bounds)
    seed = select_best_lambert_seed(
        r0_m=as_vec3(x0.r_m),
        rf_m=rf,
        v0_mps=as_vec3(x0.v_mps),
        vf_mps=vf_target,
        mu_m3ps2=mu,
        tmin_s=tfmin,
        tmax_s=tfmax,
        n_tofs=int(lambert_grid_size),
        nrevs=tuple(int(n) for n in nrevs_to_try),
    )

    tf_guess = min(max(float(seed.tof_s), tfmin), tfmax)
    ig = kepler_dense_guess(
        r0_m=as_vec3(x0.r_m),
        v0_mps=as_vec3(seed.v1_mps),
        t0_s=0.0,
        tf_s=tf_guess,
        npts=nsegs + 1,
        mu_m3ps2=mu,
    )

    return ig, {
        "seed_tof_s": float(seed.tof_s),
        "seed_longway": bool(seed.longway),
        "seed_nrev": int(seed.nrev),
        "seed_rightbranch": bool(seed.rightbranch),
        "seed_total_dv_mps": float(seed.total_dv_mps),
    }


def _find_downstream_terminal_anchor(
    phases: Sequence[Phase], start_idx: int
) -> tuple[int, np.ndarray, np.ndarray | None] | None:
    """Find the nearest downstream phase with an explicit terminal position target."""
    for idx in range(start_idx, len(phases)):
        target = terminal_target(phases[idx])
        if target is not None:
            r_target, v_target = target
            return idx, r_target, v_target
    return None


def _continuous_chain_end(phases: Sequence[Phase], start_idx: int) -> int:
    """Return the end index of the continuous-link chain starting at ``start_idx``."""
    end_idx = start_idx
    for idx in range(start_idx + 1, len(phases)):
        ph = phases[idx]
        if ph.previous is None:
            break
        link_kind = (ph.link.kind if ph.link is not None else "continuous").lower()
        if link_kind != "continuous":
            break
        end_idx = idx
    return end_idx


def _find_chain_terminal_anchor(
    phases: Sequence[Phase], start_idx: int, end_idx: int
) -> tuple[int, np.ndarray, np.ndarray | None] | None:
    """Find the furthest explicit terminal target inside a continuous chain."""
    for idx in range(end_idx, start_idx - 1, -1):
        target = terminal_target(phases[idx])
        if target is not None:
            r_target, v_target = target
            return idx, r_target, v_target
    return None


def _split_continuous_chain_times(
    *,
    start_idx: int,
    end_idx: int,
    abs_bounds: Sequence[tuple[float, float] | None],
    t_start: float,
    tf_total: float,
) -> list[float] | None:
    """Split a chain end time into monotone per-phase end times."""
    nph = end_idx - start_idx + 1
    duration = float(tf_total) - float(t_start)
    if duration <= 0.0:
        return None

    ends: list[float] = []
    prev = float(t_start)
    for local_idx, phase_idx in enumerate(range(start_idx, end_idx + 1), start=1):
        raw = float(t_start) + duration * (local_idx / nph)
        if phase_idx == end_idx:
            raw = float(tf_total)

        bounds = abs_bounds[phase_idx]
        lo = max(prev + 0.1, float(bounds[0])) if bounds is not None else prev + 0.1
        hi = float(bounds[1]) if bounds is not None else float(tf_total)
        if phase_idx == end_idx:
            lo = max(lo, float(tf_total))
            hi = min(hi, float(tf_total))

        end_t = min(max(raw, lo), hi)
        if end_t < lo - 1e-9 or end_t > hi + 1e-9:
            return None

        ends.append(float(end_t))
        prev = float(end_t)

    return ends


def continuous_chain_guesses(
    *,
    phases: Sequence[Phase],
    start_idx: int,
    abs_bounds: Sequence[tuple[float, float] | None],
    t_start: float,
    r_start_m: np.ndarray,
    v_start_mps: np.ndarray,
    mu_m3ps2: float,
    nsegs0: int,
    nsegs1: int,
    lambert_grid_size: int,
    nrevs_to_try: Sequence[int],
) -> tuple[dict[int, list[np.ndarray]], dict[int, dict[str, float | int | bool | str]]]:
    """Build one Lambert arc and split it across continuous coast phases.

    A continuous chain can span several phases before the next explicit
    terminal target. Seeding each phase independently tends to create boundary
    mismatch. This helper computes one downstream Lambert arc, splits its end
    time monotonically across phase bounds, and propagates each phase from the
    previous guess endpoint.
    """
    end_idx = _continuous_chain_end(phases, start_idx)
    if end_idx <= start_idx:
        return {}, {}

    anchor = _find_chain_terminal_anchor(phases, start_idx, end_idx)
    if anchor is None:
        return {}, {}

    anchor_idx, r_target, v_target = anchor
    anchor_bounds = abs_bounds[anchor_idx]
    if anchor_bounds is None:
        return {}, {}

    t_anchor_min, t_anchor_max = map(float, anchor_bounds)
    remain_min = max(1.0, t_anchor_min - float(t_start))
    remain_max = max(remain_min + 1.0, t_anchor_max - float(t_start))
    v_lambert_target = as_vec3(v_target) if v_target is not None else as_vec3(v_start_mps)

    try:
        seed = select_best_lambert_seed(
            r0_m=as_vec3(r_start_m),
            rf_m=as_vec3(r_target),
            v0_mps=as_vec3(v_start_mps),
            vf_mps=v_lambert_target,
            mu_m3ps2=float(mu_m3ps2),
            tmin_s=float(remain_min),
            tmax_s=float(remain_max),
            n_tofs=int(lambert_grid_size),
            nrevs=tuple(int(n) for n in nrevs_to_try),
        )
    except (ValueError, RuntimeError, ArithmeticError):
        return {}, {}

    tf_total = float(t_start + min(max(float(seed.tof_s), remain_min), remain_max))
    split_times = _split_continuous_chain_times(
        start_idx=start_idx,
        end_idx=anchor_idx,
        abs_bounds=abs_bounds,
        t_start=float(t_start),
        tf_total=float(tf_total),
    )
    if split_times is None:
        return {}, {}

    guesses: dict[int, list[np.ndarray]] = {}
    infos: dict[int, dict[str, float | int | bool | str]] = {}

    r_curr = as_vec3(r_start_m)
    v_curr = as_vec3(seed.v1_mps)
    t_curr = float(t_start)

    for phase_idx, t_end in zip(range(start_idx, anchor_idx + 1), split_times, strict=True):
        nsegs = int(nsegs0 if phase_idx == 0 else nsegs1)
        ig = kepler_dense_guess(
            r0_m=as_vec3(r_curr),
            v0_mps=as_vec3(v_curr),
            t0_s=float(t_curr),
            tf_s=float(t_end),
            npts=nsegs + 1,
            mu_m3ps2=float(mu_m3ps2),
        )
        guesses[phase_idx] = ig
        infos[phase_idx] = {
            "guess_kind": "lambert_continuous_chain",
            "guess_anchor_phase_index": int(anchor_idx),
            "guess_anchor_phase_name": phases[anchor_idx].name,
            "guess_chain_start_index": int(start_idx),
            "guess_chain_end_index": int(anchor_idx),
            "guess_phase_tf_s": float(t_end),
            "seed_tof_s": float(seed.tof_s),
            "seed_longway": bool(seed.longway),
            "seed_nrev": int(seed.nrev),
            "seed_rightbranch": bool(seed.rightbranch),
            "seed_total_dv_mps": float(seed.total_dv_mps),
        }
        last = np.asarray(ig[-1], dtype=float)
        r_curr = as_vec3(last[0:3])
        v_curr = as_vec3(last[3:6])
        t_curr = float(last[6])

    return guesses, infos


def lambert_phase_guess(
    *,
    phase: Phase,
    phase_idx: int,
    phases: Sequence[Phase],
    abs_bounds: Sequence[tuple[float, float] | None],
    t_start: float,
    r_start_m: np.ndarray,
    v_start_mps: np.ndarray,
    mu_m3ps2: float,
    nsegs: int,
    lambert_grid_size: int,
    nrevs_to_try: Sequence[int],
) -> tuple[list[np.ndarray], dict[str, float | int | bool]] | None:
    """Build a Lambert-guided guess toward the nearest downstream terminal target.

    The Lambert arc is computed to the nearest known downstream terminal target.
    For intermediate phases, the current phase guess follows the beginning of that
    Lambert arc for this phase's own time span.
    """
    anchor = _find_downstream_terminal_anchor(phases, phase_idx)
    if anchor is None:
        return None

    anchor_idx, r_target, v_target = anchor
    anchor_bounds = abs_bounds[anchor_idx]
    if anchor_bounds is None:
        return None

    t_anchor_min, t_anchor_max = map(float, anchor_bounds)
    remain_min = max(1.0, t_anchor_min - float(t_start))
    remain_max = max(remain_min + 1.0, t_anchor_max - float(t_start))

    v_lambert_target = as_vec3(v_target) if v_target is not None else as_vec3(v_start_mps)

    try:
        seed = select_best_lambert_seed(
            r0_m=as_vec3(r_start_m),
            rf_m=as_vec3(r_target),
            v0_mps=as_vec3(v_start_mps),
            vf_mps=v_lambert_target,
            mu_m3ps2=float(mu_m3ps2),
            tmin_s=float(remain_min),
            tmax_s=float(remain_max),
            n_tofs=int(lambert_grid_size),
            nrevs=tuple(int(n) for n in nrevs_to_try),
        )
    except (ValueError, RuntimeError, ArithmeticError):
        return None

    tf_guess = fallback_end_time(
        phase=phase,
        bounds_abs=abs_bounds[phase_idx],
        t_start=float(t_start),
        r_start_m=as_vec3(r_start_m),
        v_start_mps=as_vec3(v_start_mps),
        mu_m3ps2=float(mu_m3ps2),
    )
    tf_guess = max(float(tf_guess), float(t_start) + 0.1)

    ig = kepler_dense_guess(
        r0_m=as_vec3(r_start_m),
        v0_mps=as_vec3(seed.v1_mps),
        t0_s=float(t_start),
        tf_s=float(tf_guess),
        npts=int(nsegs) + 1,
        mu_m3ps2=float(mu_m3ps2),
    )
    return ig, {
        "guess_kind": "lambert_downstream",
        "guess_anchor_phase_index": int(anchor_idx),
        "guess_anchor_phase_name": phases[anchor_idx].name,
        "seed_tof_s": float(seed.tof_s),
        "seed_longway": bool(seed.longway),
        "seed_nrev": int(seed.nrev),
        "seed_rightbranch": bool(seed.rightbranch),
        "seed_total_dv_mps": float(seed.total_dv_mps),
    }


def front_impulse_velocity_targets(phases: Sequence[Phase]) -> dict[int, np.ndarray]:
    """Seed only the first front-link impulse; later front links default to zero impulse.

    This keeps multi-link guesses close to the two-burn structure:
    - first front impulsive link: nonzero seed (midpoint in velocity space)
    - additional front impulsive links: zero seed (inherit incoming velocity)
    """
    if not phases:
        return {}

    v_start = guess_velocity_target(phases[0], "Front")
    v_end = guess_velocity_target(phases[-1], "Back")
    if v_start is None or v_end is None:
        return {}

    front_impulse_idxs: list[int] = []
    for idx, ph in enumerate(phases):
        if idx == 0 or ph.previous is None:
            continue
        link_kind = (ph.link.kind if ph.link is not None else "continuous").lower()
        if link_kind != "continuous" and phase_compiler.has_impulsive_variable(ph, "Front"):
            front_impulse_idxs.append(idx)

    if not front_impulse_idxs:
        return {}

    out: dict[int, np.ndarray] = {}
    first_idx = int(front_impulse_idxs[0])
    out[first_idx] = 0.5 * as_vec3(v_start) + 0.5 * as_vec3(v_end)
    return out


def fallback_end_time(
    *,
    phase: Phase,
    bounds_abs: tuple[float, float] | None,
    t_start: float,
    r_start_m: np.ndarray,
    v_start_mps: np.ndarray,
    mu_m3ps2: float,
) -> float:
    """Choose a practical fallback Back-time guess for a phase.

    When Lambert seeding is not available, the compiler still needs a strictly
    increasing end time inside the absolute phase bounds. This heuristic uses a
    moderate fraction of the local orbital period when one can be estimated,
    otherwise it falls back to the midpoint of the configured time window.
    """
    if bounds_abs is None:
        return float(t_start + 3600.0)

    tmin_abs, tmax_abs = map(float, bounds_abs)

    if phase.tof_is_relative and phase.tof_bounds_s is not None:
        dmin, dmax = map(float, phase.tof_bounds_s)
        dmid = 0.5 * (dmin + dmax)

        # Keep relative-duration fallback physically moderate when wide bounds are provided.
        T = estimate_orbital_period_s(r_start_m, v_start_mps, mu_m3ps2)
        if T is not None:
            dcap = max(dmin, min(dmax, float(T)))
            dguess = min(dmid, dcap)
        else:
            dguess = dmid

        dguess = max(dmin, min(dguess, dmax))
        tf_guess = float(t_start + dguess)
    else:
        tf_guess = float(0.5 * (tmin_abs + tmax_abs))

    tf_guess = min(max(tf_guess, tmin_abs), tmax_abs)
    tf_guess = max(tf_guess, float(t_start) + 0.1)
    return float(tf_guess)
