"""Adapt legacy transfer specs and Lambert seeds to the common mission compiler."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from .. import links, objectives
from ..astro.units import default_scaling
from ..compiler.resolution import resolve_mission
from ..models import Dynamics
from ..results import RendezvousResult
from ..spacecraft import Spacecraft
from ..specs import TwoImpulseFreeTimeSpec, TwoImpulsePreCoastSpec
from ..variables import ImpulsiveDeltaV
from .composable import solve_resolved_mission
from .options import SolverOptions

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
    """Translate a legacy specification once at the API boundary."""
    from ..builders import rendezvous_precoast_then_transfer, rendezvous_two_impulse

    lower, upper = spec.tf_bounds_s
    if not 0 < lower < upper:
        raise ValueError("tf_bounds_s must satisfy 0 < tfmin < tfmax")
    dynamics = Dynamics(mu_m3ps2=spec.mu_m3ps2, frame=spec.frame, scaling=default_scaling(spec))
    if isinstance(spec, TwoImpulseFreeTimeSpec):
        mission = rendezvous_two_impulse(
            spacecraft=Spacecraft(),
            dynamics=dynamics,
            initial_state=spec.x0,
            final_state=spec.xf,
            tf_bounds_s=spec.tf_bounds_s,
            nsegs=spec.nsegs,
            lambert_grid_size=spec.lambert_grid_size,
            nrevs_to_try=spec.nrevs_to_try,
        )
    else:
        earliest, latest = spec.t1_bounds_s
        if not 0 <= earliest < latest:
            raise ValueError("t1_bounds_s must satisfy 0 <= t1min < t1max")
        if upper <= earliest:
            raise ValueError("tf must be after t1: require tfmax > t1min")
        mission = rendezvous_precoast_then_transfer(
            spacecraft=Spacecraft(),
            dynamics=dynamics,
            initial_state=spec.x0,
            final_state=spec.xf,
            t1_bounds_s=spec.t1_bounds_s,
            tf_bounds_s=spec.tf_bounds_s,
            nsegs_precoast=spec.nsegs_precoast,
            nsegs_transfer=spec.nsegs_transfer,
            lambert_grid_size=spec.lambert_grid_size,
            nrevs_to_try=spec.nrevs_to_try,
            precoast_grid_size=spec.precoast_grid_size,
            limit_precoast_to_one_period=spec.limit_precoast_to_one_period,
        )
        coast, transfer = mission.phases
        coast.minimum_duration_s = spec.min_dt_precoast_s
        transfer.minimum_duration_s = spec.min_dt_transfer_s
        if spec.link_kind.lower() == "continuous":
            transfer.link = links.continuous()
        elif spec.link_kind.lower() != "impulsive":
            raise ValueError(f"Unsupported transfer link {spec.link_kind!r}")

    first, last = mission.phases[0], mission.phases[-1]
    last.name = "transfer"
    last.variables.clear()
    if spec.dv_front:
        first.variables.append(ImpulsiveDeltaV(where="Front"))
    if isinstance(spec, TwoImpulsePreCoastSpec) and spec.dv_link and last.link.is_impulsive():
        last.variables.append(ImpulsiveDeltaV(where="Front"))
    if spec.dv_back:
        last.variables.append(ImpulsiveDeltaV(where="Back"))
    mission.objectives = []
    if spec.minimize_dv:
        mission.objectives.append(objectives.minimize_total_delta_v(spec.dv_weight))
    if spec.w_time or not mission.objectives:
        mission.objectives.append(objectives.minimize_total_time(spec.w_time))
    return mission


def _solve_transfer(spec: TransferSpec, options: SolverOptions | None) -> RendezvousResult:
    """Preserve legacy result labels without creating a separate solver."""
    mission = _transfer_mission(spec)
    tf_guess_s = spec.tf_guess_s if isinstance(spec, TwoImpulseFreeTimeSpec) else None
    result = solve_resolved_mission(
        resolve_mission(mission), options or mission.solver_options, tf_guess_s=tf_guess_s
    )
    result.info["central_body"] = spec.central_body_name or spec.frame.origin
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
    return _solve_transfer(spec, options)


def solve_two_impulse_precoast(
    spec: TwoImpulsePreCoastSpec,
    *,
    options: SolverOptions | None = None,
) -> RendezvousResult:
    """Solve a coast followed by a transfer with optional boundary impulses."""
    return _solve_transfer(spec, options)
