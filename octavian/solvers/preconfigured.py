"""Adapt legacy transfer specs and Lambert seeds to the common mission compiler."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from .. import links, objectives
from ..astro.kepler import kepler_dense_guess
from ..astro.lambert import LambertSeed, select_best_lambert_seed
from ..astro.units import default_scaling
from ..compiler.guesses.initial_guesses import PhaseGuesses
from ..compiler.guesses.precoast import build_precoast_guess
from ..compiler.mission import compile_mission
from ..compiler.resolution import resolve_mission
from ..models import Dynamics
from ..phase import Phase
from ..results import RendezvousResult
from ..spacecraft import Spacecraft
from ..specs import TwoImpulseFreeTimeSpec, TwoImpulsePreCoastSpec
from .asset import solve_compiled_mission
from .options import SolverOptions
from .rendezvous_adapter import with_transfer_boundaries

if TYPE_CHECKING:
    from ..mission import Mission


TransferSpec = TwoImpulseFreeTimeSpec | TwoImpulsePreCoastSpec


def solve(spec: TransferSpec, *, options: SolverOptions | None = None) -> RendezvousResult:
    """Solve a direct or precoast transfer through the shared ASSET compiler."""
    if isinstance(spec, TwoImpulseFreeTimeSpec):
        return solve_two_impulse_free_time(spec, options=options)
    if isinstance(spec, TwoImpulsePreCoastSpec):
        return solve_two_impulse_precoast(spec, options=options)
    raise TypeError(f"Unsupported spec type: {type(spec).__name__}")


def _transfer_mission(spec: TransferSpec) -> Mission:
    """Express the fixed boundary states, impulses and costs as ordinary declarations."""
    from ..mission import Mission

    lower, upper = spec.tf_bounds_s
    if not 0 < lower < upper:
        raise ValueError("tf_bounds_s must satisfy 0 < tfmin < tfmax")
    dynamics = Dynamics(mu_m3ps2=spec.mu_m3ps2, frame=spec.frame, scaling=default_scaling(spec))
    vehicle = Spacecraft()
    transfer = Phase(
        name="transfer",
        dynamics=dynamics,
        spacecraft=vehicle,
        tof_bounds_s=spec.tf_bounds_s,
    )
    phases = [transfer]
    if isinstance(spec, TwoImpulsePreCoastSpec):
        earliest, latest = spec.t1_bounds_s
        if not 0 <= earliest < latest:
            raise ValueError("t1_bounds_s must satisfy 0 <= t1min < t1max")
        if upper <= earliest:
            raise ValueError("tf must be after t1: require tfmax > t1min")
        coast = Phase(
            name="precoast", dynamics=dynamics, spacecraft=vehicle, tof_bounds_s=spec.t1_bounds_s
        )
        phases.insert(0, coast)
        transfer.previous = coast
        if spec.link_kind.lower() == "continuous":
            transfer.link = links.continuous()
        elif spec.link_kind.lower() == "impulsive":
            transfer.link = links.impulsive()
        else:
            raise ValueError(f"Unsupported transfer link {spec.link_kind!r}")

    costs = []
    if spec.minimize_dv:
        costs.append(objectives.minimize_total_delta_v(spec.dv_weight))
    if spec.w_time or not costs:
        # A zero time cost expresses feasibility without the default delta-v cost.
        costs.append(objectives.minimize_total_time(spec.w_time))
    # Keeping time and position in the same equality preserves the sparse
    # ordering used by the original transfer specs and their local optima.
    return with_transfer_boundaries(
        Mission(phases=phases, objectives=costs), spec, group_start_time=True
    )


def _solve_transfer(
    spec: TransferSpec,
    mission: Mission,
    guesses: PhaseGuesses,
    seed: LambertSeed,
    options: SolverOptions | None,
) -> RendezvousResult:
    """Preserve the legacy seed and result fields around one compilation path."""
    durations = None
    if isinstance(spec, TwoImpulsePreCoastSpec):
        durations = (spec.min_dt_precoast_s, spec.min_dt_transfer_s)
    resolved = resolve_mission(mission, minimum_durations_s=durations)
    compiled = compile_mission(resolved, options or SolverOptions(), guesses=guesses)
    result = solve_compiled_mission(compiled)
    result.info.update(
        central_body=spec.central_body_name or spec.frame.origin,
        tf_sol_s=result.tf_s(),
        seed_longway=seed.longway,
        seed_nrev=seed.nrev,
        seed_rightbranch=seed.rightbranch,
        seed_total_dv_mps=seed.total_dv_mps,
    )
    if isinstance(spec, TwoImpulseFreeTimeSpec):
        result.info["seed_tof_s"] = seed.tof_s
    else:
        result.info.update(
            t1_sol_s=result.info["phase_segments"][0]["t_end_s"],
            seed_precoast_s=float(guesses.rows[0][-1][6]),
            seed_dt_s=seed.tof_s,
            precoast_seed_score_mps=seed.total_dv_mps,
        )

    labels = {
        "Δv (start)": "Δv1 (start)",
        "Δv (transfer front/link)": "Δv1 (link)",
        "Δv (terminal)": "Δv2 (end)",
    }
    result.maneuvers = [
        replace(burn, name=labels.get(burn.name, burn.name)) for burn in result.maneuvers
    ]
    return result


def solve_two_impulse_free_time(
    spec: TwoImpulseFreeTimeSpec,
    *,
    options: SolverOptions | None = None,
) -> RendezvousResult:
    """Solve a bounded free-time transfer using the requested Lambert search."""
    mission = _transfer_mission(spec)
    lower, upper = spec.tf_bounds_s
    seed = select_best_lambert_seed(
        r0_m=spec.x0.r_m,
        rf_m=spec.xf.r_m,
        v0_mps=spec.x0.v_mps,
        vf_mps=spec.xf.v_mps,
        mu_m3ps2=spec.mu_m3ps2,
        tmin_s=lower,
        tmax_s=upper,
        n_tofs=spec.lambert_grid_size,
        nrevs=spec.nrevs_to_try,
    )
    end = seed.tof_s if spec.tf_guess_s is None else spec.tf_guess_s
    rows = kepler_dense_guess(
        r0_m=spec.x0.r_m,
        v0_mps=seed.v1_mps,
        t0_s=0.0,
        tf_s=min(max(end, lower), upper),
        npts=spec.nsegs + 1,
        mu_m3ps2=spec.mu_m3ps2,
    )
    return _solve_transfer(spec, mission, PhaseGuesses({0: rows}), seed, options)


def solve_two_impulse_precoast(
    spec: TwoImpulsePreCoastSpec,
    *,
    options: SolverOptions | None = None,
) -> RendezvousResult:
    """Solve a coast followed by a transfer with optional boundary impulses."""
    mission = _transfer_mission(spec)
    guess = build_precoast_guess(
        spec.x0,
        spec.xf,
        mu_m3ps2=spec.mu_m3ps2,
        coast_bounds_s=spec.t1_bounds_s,
        final_bounds_s=spec.tf_bounds_s,
        min_coast_s=spec.min_dt_precoast_s,
        min_transfer_s=spec.min_dt_transfer_s,
        coast_segments=spec.nsegs_precoast,
        transfer_segments=spec.nsegs_transfer,
        precoast_grid_size=spec.precoast_grid_size,
        lambert_grid_size=spec.lambert_grid_size,
        nrevs_to_try=spec.nrevs_to_try,
        limit_precoast_to_one_period=spec.limit_precoast_to_one_period,
    )
    if guess.lambert is None:
        raise RuntimeError("Failed to find any feasible pre-coast + Lambert seed.")
    guesses = PhaseGuesses({0: guess.coast, 1: guess.transfer})
    return _solve_transfer(spec, mission, guesses, guess.lambert, options)
