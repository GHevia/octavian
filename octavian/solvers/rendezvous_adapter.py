"""Translate simple rendezvous inputs and preserve their Lambert seed settings."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from .. import constraints
from ..dynamics import DynamicsModel
from ..objectives import MinimizeDeltaV, MinimizeTime, resolve_objectives
from ..specs import TwoImpulseFreeTimeSpec, TwoImpulsePreCoastSpec
from ..variables import ImpulsiveDeltaV

if TYPE_CHECKING:
    from ..mission import Mission


class MissionBuildError(ValueError):
    """Raised when a mission cannot be mapped to a supported solver."""


def can_use_transfer_spec(mission: Mission) -> bool:
    """Return whether the legacy Lambert search can represent the whole mission."""
    costs = resolve_objectives(mission.objectives, mission.w_time)
    phases = mission.phases
    if len(phases) not in (1, 2):
        return False
    if len(phases) == 2:
        coast, transfer = phases
        if coast.mode.lower() != "coast" or transfer.tof_is_relative:
            return False
        # A transfer spec carries a single force model and coordinate frame.
        first, second = coast.dynamics, transfer.dynamics
        if first is None or second is None:
            return False
        if first.frame != second.frame or first.mu_m3ps2 != second.mu_m3ps2:
            return False
        if first.scaling != second.scaling:
            return False
    for cost in costs:
        # A subclass can override apply() even when it uses a built-in kind.
        if type(cost) not in (MinimizeDeltaV, MinimizeTime):
            return False
    for phase in phases:
        if phase.mode.lower() not in ("coast", "rendezvous", "transfer"):
            return False
        if phase.variables or phase.constraints or phase.initial_guess is not None:
            return False
        dynamics = phase.dynamics
        if dynamics is not None and (dynamics.model is not None or dynamics.has_perturbations()):
            return False
    return True


def expand_rendezvous(mission: Mission) -> Mission:
    """Keep implicit rendezvous endpoints and impulses when using a general seed.

    A hand-built composable phase uses its state fields as seed anchors. A quick
    rendezvous instead promises both endpoint states and a specific impulse
    pattern. Make that pattern explicit on copies so retries never add duplicates.
    """
    phases = mission.phases
    if len(phases) not in (1, 2) or phases[-1].mode.lower() not in ("rendezvous", "transfer"):
        return mission
    if len(phases) == 2 and phases[0].mode.lower() != "coast":
        return mission
    for phase in phases:
        if phase.variables or any(c.kind in ("state", "position") for c in phase.constraints):
            return mission
        model = phase.dynamics.model if phase.dynamics is not None else None
        if model is not None and not isinstance(model, DynamicsModel):
            return mission

    return with_transfer_boundaries(mission, to_spec(mission))


def with_transfer_boundaries(
    mission: Mission,
    spec: TwoImpulseFreeTimeSpec | TwoImpulsePreCoastSpec,
    *,
    group_start_time: bool = False,
) -> Mission:
    """Express the rendezvous promises as explicit boundary conditions on copies."""
    phases = mission.phases
    groups = ("R", "V", "t") if group_start_time else ("R", "V")
    start = constraints.state(spec.x0, where="Front", groups=groups)
    end = constraints.state(spec.xf, where="Back")
    transfer = replace(
        phases[-1],
        constraints=[*phases[-1].constraints, end],
        variables=[],
        tof_bounds_s=spec.tf_bounds_s,
    )
    if spec.dv_back:
        transfer.variables.append(ImpulsiveDeltaV(where="Back"))

    if isinstance(spec, TwoImpulseFreeTimeSpec):
        transfer.constraints.insert(0, start)
        if spec.dv_front:
            transfer.variables.append(ImpulsiveDeltaV(where="Front"))
        return replace(mission, phases=[transfer])

    coast = replace(
        phases[0],
        constraints=[*phases[0].constraints, start],
        variables=[],
        tof_bounds_s=spec.t1_bounds_s,
    )
    if spec.dv_front:
        coast.variables.append(ImpulsiveDeltaV(where="Front"))
    transfer.previous = coast
    if spec.dv_link and spec.link_kind.lower() != "continuous":
        transfer.variables.append(ImpulsiveDeltaV(where="Front"))
    return replace(mission, phases=[coast, transfer])


def to_spec(
    mission: Mission,
) -> TwoImpulseFreeTimeSpec | TwoImpulsePreCoastSpec:
    """Map a mission into one of the built-in preconfigured transfer specs.

    This is the adapter between the mission-script API and the fixed-shape
    rendezvous seed generators. Only simple one-phase and two-phase mission structures
    can be represented here. Anything with explicit composable variables,
    finite burns, perturbations, or richer constraints should be compiled directly.
    """
    phases = list(mission.phases)

    costs = resolve_objectives(mission.objectives, mission.w_time)
    weights = {cost.kind: cost.weight for cost in costs}

    if len(phases) == 1:
        phase = phases[0]
        if phase.initial_state is None or phase.final_state is None:
            raise MissionBuildError("Single-phase mission requires initial_state and final_state.")
        final_time_bounds_s = phase.tof_bounds_s or (600.0, 7200.0)

        normalized_mode = (phase.mode or "").lower()
        if phase.events:
            has_front_impulse = phase.has_impulse("front")
            has_back_impulse = phase.has_impulse("back")
        else:
            has_front_impulse = normalized_mode in ("rendezvous", "transfer")
            has_back_impulse = normalized_mode in ("rendezvous", "transfer")

        return TwoImpulseFreeTimeSpec(
            x0=phase.initial_state,
            xf=phase.final_state,
            tf_bounds_s=final_time_bounds_s,
            mu_m3ps2=float(phase.dynamics.mu_m3ps2),
            central_body_name=(
                phase.dynamics.central_body.name
                if phase.dynamics.central_body is not None
                else phase.dynamics.frame.origin
            ),
            frame=phase.dynamics.frame,
            scaling=phase.dynamics.scaling,
            nsegs=int(mission.mesh_nsegs_transfer),
            w_time=weights.get("time", 0.0),
            lambert_grid_size=int(mission.lambert_grid_size),
            nrevs_to_try=tuple(int(revolution_count) for revolution_count in mission.nrevs_to_try),
            minimize_dv="delta_v" in weights,
            dv_weight=weights.get("delta_v", 1.0),
            minimize_time="time" in weights,
            dv_front=bool(has_front_impulse),
            dv_back=bool(has_back_impulse),
        )

    if len(phases) == 2:
        precoast_phase, transfer_phase = phases
        if precoast_phase.mode.lower() != "coast":
            raise MissionBuildError("Two-phase missions must start with a 'coast' phase.")
        if precoast_phase.initial_state is None:
            raise MissionBuildError("Precoast phase requires initial_state.")
        if transfer_phase.final_state is None:
            raise MissionBuildError("Rendezvous/transfer phase requires final_state.")

        precoast_bounds_s = precoast_phase.tof_bounds_s or (0.0, 1800.0)
        transfer_bounds_s = transfer_phase.tof_bounds_s or (600.0, 7200.0)
        has_precoast_front_impulse = (
            precoast_phase.has_impulse("front") if precoast_phase.events else False
        )

        link_kind = transfer_phase.link.kind if transfer_phase.link is not None else "continuous"
        has_impulsive_link = link_kind.lower() == "impulsive"

        normalized_transfer_mode = (transfer_phase.mode or "").lower()
        has_terminal_impulse = (
            transfer_phase.has_impulse("back")
            if transfer_phase.events
            else normalized_transfer_mode in ("rendezvous", "transfer")
        )

        return TwoImpulsePreCoastSpec(
            x0=precoast_phase.initial_state,
            xf=transfer_phase.final_state,
            t1_bounds_s=precoast_bounds_s,
            tf_bounds_s=transfer_bounds_s,
            mu_m3ps2=float(transfer_phase.dynamics.mu_m3ps2),
            central_body_name=(
                transfer_phase.dynamics.central_body.name
                if transfer_phase.dynamics.central_body is not None
                else transfer_phase.dynamics.frame.origin
            ),
            frame=transfer_phase.dynamics.frame,
            scaling=transfer_phase.dynamics.scaling,
            nsegs_precoast=int(mission.mesh_nsegs_precoast),
            nsegs_transfer=int(mission.mesh_nsegs_transfer),
            w_time=weights.get("time", 0.0),
            precoast_grid_size=int(mission.precoast_grid_size),
            limit_precoast_to_one_period=bool(mission.limit_precoast_to_one_period),
            lambert_grid_size=int(mission.lambert_grid_size),
            nrevs_to_try=tuple(int(revolution_count) for revolution_count in mission.nrevs_to_try),
            minimize_dv="delta_v" in weights,
            dv_weight=weights.get("delta_v", 1.0),
            minimize_time="time" in weights,
            dv_front=bool(has_precoast_front_impulse),
            dv_link=bool(has_impulsive_link),
            dv_back=bool(has_terminal_impulse),
            link_kind=str(link_kind),
        )

    raise MissionBuildError(
        "Unsupported mission structure for v0.x solver mapping. "
        "Use a single transfer/rendezvous phase or a (coast, transfer/rendezvous) pair."
    )
