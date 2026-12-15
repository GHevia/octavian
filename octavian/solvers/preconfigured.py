"""Preconfigured impulsive transfer solvers built on ASSET's UpdatedInterface.

Key correctness notes (from ASSET source/examples):
- **Time is not a state**. Time is the phase time variable (ODEArguments.TVar()) and
  appears in the phase variable stack after X: for XVars=6, the time index is 6.
- Use **Vgroups** in the ODE ("R", "V", "t"/"time") so constraints can refer
  to semantic groups (see `examples/UpdatedInterface/Delta3Launch.py` in ASSET).

This module owns Octavian's built-in, preconfigured two-impulse problem shapes.
It is separate from the composable compiler: callers provide a typed problem
specification, and this backend builds one of the fixed ASSET OCP layouts below.
Everything remains dimensional at the user API and relies on ASSET auto-scaling.
"""

from __future__ import annotations

import numpy as np

from .._asset import (
    Tmodes,
    add_back_time_bound,
    configure_optimizer,
    oc,
    require_asset,
    set_ocp_threads,
    solve_with_standard_sequence,
    vf,
)
from ..astro.kepler import estimate_orbital_period_s, kepler_dense_guess, propagate_cartesian_rv
from ..astro.lambert import LambertSeed, select_best_lambert_seed
from ..astro.types import as_vec3
from ..astro.units import default_scaling
from ..dynamics import TwoBodyECI
from ..result import RendezvousResult
from ..specs import TwoImpulseFreeTimeSpec, TwoImpulsePreCoastSpec
from ..types import Maneuver
from .options import SolverOptions


def _require_asset() -> None:
    """Raise a clear error if ASSET is not installed."""
    require_asset("optimization solves")


def solve(
    spec: TwoImpulseFreeTimeSpec | TwoImpulsePreCoastSpec,
    *,
    options: SolverOptions | None = None,
) -> RendezvousResult:
    """Solve a preconfigured transfer specification with the matching backend.

    This dispatcher is intentionally small: the typed spec determines which
    fixed OCP layout is built. More open-ended mission scripts should enter
    through the composable backend instead.

    Args:
        spec: Rendezvous problem specification.
        options: Optional solver configuration overrides.

    Returns:
        The solver result for the provided specification.

    Raises:
        TypeError: If ``spec`` is not a supported rendezvous spec type.
    """
    if isinstance(spec, TwoImpulseFreeTimeSpec):
        return solve_two_impulse_free_time(spec, options=options)
    if isinstance(spec, TwoImpulsePreCoastSpec):
        return solve_two_impulse_precoast(spec, options=options)
    raise TypeError(f"Unsupported spec type: {type(spec).__name__}")


def solve_two_impulse_free_time(
    spec: TwoImpulseFreeTimeSpec,
    *,
    options: SolverOptions | None = None,
) -> RendezvousResult:
    """Solve a single-phase two-impulse transfer with bounded final time.

    The initial guess is Lambert-seeded, then propagated into an ASSET LGL mesh
    with the Lambert departure velocity. Boundary position constraints are hard;
    optional velocity constraints are applied only when the spec disables the
    corresponding impulsive boundary. Delta-v objectives are expressed as
    boundary velocity mismatches.

    Args:
        spec: Single-phase rendezvous specification.
        options: Optional solver configuration overrides.

    Returns:
        The optimized rendezvous result.

    Raises:
        RuntimeError: If ASSET is not installed.
        ValueError: If the time bounds are invalid.
    """
    _require_asset()
    tfmin, tfmax = map(float, spec.tf_bounds_s)
    if not (tfmin > 0.0 and tfmax > tfmin):
        raise ValueError("tf_bounds_s must satisfy 0 < tfmin < tfmax")

    solver_scaling = default_scaling(spec)
    r_unit = solver_scaling.length_m
    v_unit = solver_scaling.velocity_mps
    t_unit = solver_scaling.time_s

    ode = TwoBodyECI(mu_m3ps2=float(spec.mu_m3ps2))
    t0 = 0.0

    seed = select_best_lambert_seed(
        r0_m=as_vec3(spec.x0.r_m),
        rf_m=as_vec3(spec.xf.r_m),
        v0_mps=as_vec3(spec.x0.v_mps),
        vf_mps=as_vec3(spec.xf.v_mps),
        mu_m3ps2=float(spec.mu_m3ps2),
        tmin_s=tfmin,
        tmax_s=tfmax,
        n_tofs=int(spec.lambert_grid_size),
        nrevs=tuple(int(n) for n in spec.nrevs_to_try),
    )

    tf_guess = float(spec.tf_guess_s) if spec.tf_guess_s is not None else float(seed.tof_s)
    tf_guess = min(max(tf_guess, tfmin), tfmax)

    # Initial guess: Kepler propagation from Lambert departure velocity
    ig = kepler_dense_guess(
        r0_m=as_vec3(spec.x0.r_m),
        v0_mps=as_vec3(seed.v1_mps),
        t0_s=t0,
        tf_s=tf_guess,
        npts=int(spec.nsegs) + 1,
        mu_m3ps2=float(spec.mu_m3ps2),
    )

    phase = ode.phase(Tmodes.LGL3, ig, int(spec.nsegs))

    # Constraints: fix start R and time, fix end R, bound end time (time index = 6)
    phase.addBoundaryValue("Front", ["R", "t"], np.hstack([as_vec3(spec.x0.r_m), [t0]]))
    phase.addBoundaryValue("Back", ["R"], as_vec3(spec.xf.r_m))

    # Back time bound
    add_back_time_bound(phase, 6, tfmin, tfmax)

    # Optional: if boundary impulses are disabled, fix boundary velocity to the provided boundary state.
    if not spec.dv_front:
        phase.addBoundaryValue("Front", ["V"], as_vec3(spec.x0.v_mps))
    if not spec.dv_back:
        phase.addBoundaryValue("Back", ["V"], as_vec3(spec.xf.v_mps))

    # Objectives (explicit):
    #  - If minimize_dv: include Δv penalties at enabled impulsive boundaries.
    #  - If w_time != 0: include w_time * tf at Back.
    v0 = as_vec3(spec.x0.v_mps)
    vf_ = as_vec3(spec.xf.v_mps)

    vel_obj_scale = 1.0 / float(v_unit)

    if spec.minimize_dv:
        w_dv = float(spec.dv_weight)

        if spec.dv_front:
            a = vf.Arguments(3)
            dv1 = vf.sqrt((a - v0).dot(a - v0))
            phase.addStateObjective("Front", w_dv * dv1, [3, 4, 5], [], [], AutoScale=vel_obj_scale)

        if spec.dv_back:
            b = vf.Arguments(3)
            dv2 = vf.sqrt((vf_ - b).dot(vf_ - b))
            phase.addStateObjective("Back", w_dv * dv2, [3, 4, 5], [], [], AutoScale=vel_obj_scale)

    phase.addLowerDeltaTimeBound(0.1)

    if float(spec.w_time) != 0.0:
        at = vf.Arguments(1).tolist()[0]
        phase.addStateObjective(
            "Back", float(spec.w_time) * at, [6], [], [], AutoScale=1.0 / float(t_unit)
        )

    ocp = oc.OptimalControlProblem()
    ocp.addPhase(phase)

    opts = options or SolverOptions()
    configure_optimizer(ocp.optimizer, opts)
    set_ocp_threads(ocp, opts.asset_threads)

    if opts.transcription_mode != "LGL3":
        phase.switchTranscriptionMode(opts.transcription_mode)
    phase.setAutoScaling(bool(opts.enable_auto_scaling))
    phase.setUnits(R=r_unit, V=v_unit, t=t_unit)
    phase.setAdaptiveMesh(bool(opts.enable_adaptive_mesh))
    ocp.setAutoScaling(True, True)
    ocp.setAdaptiveMesh(bool(opts.enable_adaptive_mesh))
    ocp.PrintMeshInfo = False

    solve_report = solve_with_standard_sequence(ocp, phases=(phase,))

    traj = np.asarray(phase.returnTraj(), dtype=np.float64)
    # traj columns for XVars=6,UVars=0 typically: [x0..x5, t]
    v_front = traj[0, 3:6]
    v_back = traj[-1, 3:6]

    dv1 = v_front - v0
    dv2 = vf_ - v_back

    maneuvers = [
        Maneuver(r_m=traj[0, 0:3], t_s=float(traj[0, 6]), dv_mps=dv1, name="Δv1 (start)"),
        Maneuver(r_m=traj[-1, 0:3], t_s=float(traj[-1, 6]), dv_mps=dv2, name="Δv2 (end)"),
    ]

    return RendezvousResult(
        converged=solve_report.feasible,
        asset_phases=(phase,),
        asset_odes=(ode,),
        traj=traj,
        maneuvers=maneuvers,
        last_obj=float(getattr(ocp.optimizer, "LastObjVal", np.nan)),
        info={
            "solve_report": solve_report.to_dict(),
            "optimization_phases": list(solve_report.optimization_phases),
            "phase_time_columns": [6],
            "tf_sol_s": float(traj[-1, 6]),
            "transcription_mode": opts.transcription_mode,
            "r_unit_m": r_unit,
            "v_unit_mps": v_unit,
            "t_unit_s": t_unit,
            "scaling": solver_scaling.to_dict(),
            "frame": spec.frame.to_dict(),
            "central_body": spec.central_body_name or spec.frame.origin,
            "mu_m3ps2": float(spec.mu_m3ps2),
            "state_layouts": ["cartesian"],
            "seed_tof_s": seed.tof_s,
            "seed_longway": seed.longway,
            "seed_nrev": seed.nrev,
            "seed_rightbranch": seed.rightbranch,
            "seed_total_dv_mps": seed.total_dv_mps,
        },
    )


def solve_two_impulse_precoast(
    spec: TwoImpulsePreCoastSpec,
    *,
    options: SolverOptions | None = None,
) -> RendezvousResult:
    """Solve a two-phase transfer with a variable coast before the impulse arc.

    The backend sweeps candidate precoast durations, propagates the initial
    state to each candidate link point, scores Lambert transfers from that point
    to the terminal position, and uses the best candidate to seed two ASSET
    phases. The compiled OCP then optimizes the precoast duration, transfer
    duration, link impulse, and optional boundary impulses together.

    Args:
        spec: Precoast rendezvous specification.
        options: Optional solver configuration overrides.

    Returns:
        The optimized rendezvous result.

    Raises:
        RuntimeError: If ASSET is not installed or no feasible seed is found.
        ValueError: If the precoast or transfer time bounds are invalid.
    """
    _require_asset()
    t1min, t1max = map(float, spec.t1_bounds_s)
    tfmin, tfmax = map(float, spec.tf_bounds_s)

    if not (t1min >= 0.0 and t1max > t1min):
        raise ValueError("t1_bounds_s must satisfy 0 <= t1min < t1max")
    if not (tfmin > 0.0 and tfmax > tfmin):
        raise ValueError("tf_bounds_s must satisfy 0 < tfmin < tfmax")
    if tfmax <= t1min:
        raise ValueError("tf must be after t1: require tfmax > t1min")

    solver_scaling = default_scaling(spec)
    r_unit = solver_scaling.length_m
    v_unit = solver_scaling.velocity_mps
    t_unit = solver_scaling.time_s
    _require_asset()

    mu = float(spec.mu_m3ps2)
    ode = TwoBodyECI(mu_m3ps2=mu)
    t0 = 0.0

    # Seed both phases with positive durations inside the requested time bounds.
    min_precoast = float(spec.min_dt_precoast_s)
    min_transfer = float(spec.min_dt_transfer_s)
    if not all(np.isfinite(dt) and dt > 0.0 for dt in (min_precoast, min_transfer)):
        raise ValueError("Minimum precoast and transfer durations must be finite and positive")
    seed_t1_min = max(t1min, min_precoast)
    seed_t1_max = min(t1max, tfmax - min_transfer)
    if seed_t1_max < seed_t1_min:
        raise ValueError(
            "Time bounds leave no room for the minimum precoast and transfer durations"
        )

    n_t1 = max(int(spec.precoast_grid_size), 2)
    t1_candidates = np.linspace(seed_t1_min, seed_t1_max, n_t1)

    if bool(spec.limit_precoast_to_one_period):
        T0 = estimate_orbital_period_s(spec.x0.r_m, spec.x0.v_mps, mu)
        if T0 is not None:
            span = seed_t1_max - seed_t1_min
            if span > 1.5 * T0:
                t1_candidates = np.linspace(seed_t1_min, min(seed_t1_min + T0, seed_t1_max), n_t1)

    rv0 = np.hstack([as_vec3(spec.x0.r_m), as_vec3(spec.x0.v_mps)])

    best = None
    for t1_try in t1_candidates:
        try:
            rv1 = propagate_cartesian_rv(rv0, float(t1_try - t0), mu)
        except Exception:
            continue
        r1 = rv1[0:3]
        v1_minus = rv1[3:6]

        dtmin = max(min_transfer, tfmin - float(t1_try))
        dtmax = tfmax - float(t1_try)
        if dtmax <= dtmin:
            continue

        seed = select_best_lambert_seed(
            r0_m=as_vec3(r1),
            rf_m=as_vec3(spec.xf.r_m),
            v0_mps=as_vec3(v1_minus),
            vf_mps=as_vec3(spec.xf.v_mps),
            mu_m3ps2=mu,
            tmin_s=float(dtmin),
            tmax_s=float(dtmax),
            n_tofs=int(spec.lambert_grid_size),
            nrevs=tuple(int(n) for n in spec.nrevs_to_try),
        )

        dv1 = as_vec3(seed.v1_mps) - as_vec3(v1_minus)
        dv2 = as_vec3(spec.xf.v_mps) - as_vec3(seed.v2_mps)
        score = float(np.linalg.norm(dv1) + np.linalg.norm(dv2))
        if best is None or score < best["score"]:
            best = {"t1": float(t1_try), "rv1": rv1, "seed": seed, "score": score}

    if best is None:
        raise RuntimeError("Failed to find any feasible pre-coast + Lambert seed.")

    t1_guess = float(best["t1"])
    rv1_guess = np.asarray(best["rv1"], dtype=float).reshape(6)
    r1_guess = rv1_guess[0:3]
    seed: LambertSeed = best["seed"]

    tf_guess = float(t1_guess + seed.tof_s)
    v1_plus_guess = as_vec3(seed.v1_mps)

    # Dense guesses for both phases
    ig0 = kepler_dense_guess(
        r0_m=as_vec3(spec.x0.r_m),
        v0_mps=as_vec3(spec.x0.v_mps),
        t0_s=t0,
        tf_s=t1_guess,
        npts=int(spec.nsegs_precoast) + 1,
        mu_m3ps2=mu,
    )
    ig1 = kepler_dense_guess(
        r0_m=as_vec3(r1_guess),
        v0_mps=v1_plus_guess,
        t0_s=t1_guess,
        tf_s=tf_guess,
        npts=int(spec.nsegs_transfer) + 1,
        mu_m3ps2=mu,
    )

    phase0 = ode.phase(Tmodes.LGL3, ig0, int(spec.nsegs_precoast))
    phase1 = ode.phase(Tmodes.LGL3, ig1, int(spec.nsegs_transfer))

    # Phase 0 boundary: fix full state and t0, bound t1 (time index 6)

    if spec.dv_front:
        phase0.addBoundaryValue("Front", ["R", "t"], np.hstack([as_vec3(spec.x0.r_m), [t0]]))
    else:
        phase0.addBoundaryValue(
            "Front",
            ["R", "V", "t"],
            np.hstack([as_vec3(spec.x0.r_m), as_vec3(spec.x0.v_mps), [t0]]),
        )
    add_back_time_bound(phase0, 6, t1min, t1max)
    phase0.addLowerDeltaTimeBound(float(spec.min_dt_precoast_s))

    # Phase 1 boundary: fix final position, bound tf
    phase1.addBoundaryValue("Back", ["R"], as_vec3(spec.xf.r_m))
    # Optional: if terminal impulse is disabled, fix final velocity.
    if not spec.dv_back:
        phase1.addBoundaryValue("Back", ["V"], as_vec3(spec.xf.v_mps))
    add_back_time_bound(phase1, 6, tfmin, tfmax)
    phase1.addLowerDeltaTimeBound(float(spec.min_dt_transfer_s))

    ocp = oc.OptimalControlProblem()
    ocp.addPhase(phase0)
    ocp.addPhase(phase1)

    # Link constraints: choose continuity groups based on spec.link_kind
    if spec.link_kind.lower() == "continuous":
        ocp.addForwardLinkEqualCon(phase0, phase1, ["R", "V", "t"])
    else:
        ocp.addForwardLinkEqualCon(phase0, phase1, ["R", "t"])

    # Objectives (explicit):

    vel_obj_scale = 1.0 / float(v_unit)

    if spec.minimize_dv:
        w_dv = float(spec.dv_weight)

        # Optional initial Δv0 at phase0 Front
        if spec.dv_front:
            v0 = as_vec3(spec.x0.v_mps)
            a0 = vf.Arguments(3)
            dv0 = vf.sqrt((a0 - v0).dot(a0 - v0))
            phase0.addStateObjective(
                "Front", w_dv * dv0, [3, 4, 5], [], [], AutoScale=vel_obj_scale
            )

        # Link Δv1 only for impulsive links
        if (
            spec.dv_link
            and spec.link_kind.lower() != "continuous"
        ):
            a = vf.Arguments(6)
            v_minus = a.head(3)
            v_plus = a.segment(3, 3)
            dv = v_plus - v_minus
            dv1 = vf.sqrt(dv.dot(dv))
            ocp.addLinkObjective(
                w_dv * dv1,
                phase0,
                "Back",
                [3, 4, 5],
                [],
                [],
                phase1,
                "Front",
                [3, 4, 5],
                [],
                [],
                [],
                AutoScale=vel_obj_scale,
            )

        # Terminal Δv2
        if spec.dv_back:
            vf_ = as_vec3(spec.xf.v_mps)
            b = vf.Arguments(3)
            dv2 = vf.sqrt((vf_ - b).dot(vf_ - b))
            phase1.addStateObjective("Back", w_dv * dv2, [3, 4, 5], [], [], AutoScale=vel_obj_scale)

    if float(spec.w_time) != 0.0:
        at = vf.Arguments(1).tolist()[0]
        phase1.addStateObjective(
            "Back", float(spec.w_time) * at, [6], [], [], AutoScale=1.0 / float(t_unit)
        )

    ocp.optimizer.set_AccKKTtol(1e-6)

    opts = options or SolverOptions()
    configure_optimizer(ocp.optimizer, opts)
    set_ocp_threads(ocp, opts.asset_threads)

    for phase in [phase1, phase0]:
        if opts.transcription_mode != "LGL3":
            phase.switchTranscriptionMode(opts.transcription_mode)
        phase.setAutoScaling(bool(opts.enable_auto_scaling))
        phase.setUnits(R=r_unit, V=v_unit, t=t_unit)
        phase.setAdaptiveMesh(bool(opts.enable_adaptive_mesh))

    ocp.setAutoScaling(True, True)
    ocp.setAdaptiveMesh(bool(opts.enable_adaptive_mesh))
    ocp.PrintMeshInfo = False

    solve_report = solve_with_standard_sequence(ocp, phases=(phase0, phase1))

    traj0 = np.asarray(phase0.returnTraj(), dtype=np.float64)
    traj1 = np.asarray(phase1.returnTraj(), dtype=np.float64)
    traj = np.vstack([traj0, traj1[1:, :]])

    v1m = traj0[-1, 3:6]
    v1p = traj1[0, 3:6]
    dv1 = v1p - v1m

    vf_target = as_vec3(spec.xf.v_mps)

    v2m = traj1[-1, 3:6]
    dv2 = vf_target - v2m

    maneuvers = [
        Maneuver(r_m=traj0[-1, 0:3], t_s=float(traj0[-1, 6]), dv_mps=dv1, name="Δv1 (link)"),
    ]
    if spec.dv_back:
        maneuvers.append(
            Maneuver(r_m=traj1[-1, 0:3], t_s=float(traj1[-1, 6]), dv_mps=dv2, name="Δv2 (end)")
        )

    return RendezvousResult(
        converged=solve_report.feasible,
        asset_phases=(phase0, phase1),
        asset_odes=(ode, ode),
        traj=traj,
        maneuvers=maneuvers,
        last_obj=float(getattr(ocp.optimizer, "LastObjVal", np.nan)),
        info={
            "solve_report": solve_report.to_dict(),
            "optimization_phases": list(solve_report.optimization_phases),
            "phase_time_columns": [6, 6],
            "t1_sol_s": float(traj0[-1, 6]),
            "tf_sol_s": float(traj1[-1, 6]),
            "r_unit_m": r_unit,
            "v_unit_mps": v_unit,
            "t_unit_s": t_unit,
            "scaling": solver_scaling.to_dict(),
            "frame": spec.frame.to_dict(),
            "central_body": spec.central_body_name or spec.frame.origin,
            "mu_m3ps2": float(spec.mu_m3ps2),
            "state_layouts": ["cartesian", "cartesian"],
            "seed_dt_s": seed.tof_s,
            "seed_longway": seed.longway,
            "seed_nrev": seed.nrev,
            "seed_rightbranch": seed.rightbranch,
            "seed_total_dv_mps": seed.total_dv_mps,
            "seed_precoast_s": t1_guess,
            "precoast_seed_score_mps": float(best["score"]),
        },
    )
