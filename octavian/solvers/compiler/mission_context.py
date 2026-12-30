"""Validate a phase chain and resolve the shared inputs for one solve."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ...astro.units import endpoint_scaling
from ...cislunar import CR3BPSystem
from ...coordinates import SolverScaling, StateLayout
from ...dynamics import DynamicsContext, DynamicsModel, ThirdBodyTable
from ...guesses import LowThrustQLawGuess
from ...objectives import Objective, resolve_objectives
from ...phase import Phase
from ...relative import SolarDirectionTable
from ...time import normalize_time_bounds
from .. import constraint_compiler
from ..relative_environment import build_solar_direction_tables
from ..third_bodies import build_third_body_tables, sun_table_for_phase, tables_for_phase
from . import phase_models
from .phase_dynamics import model_for_phase

if TYPE_CHECKING:  # pragma: no cover
    from ...mission import Mission


@dataclass(frozen=True, slots=True)
class ResolvedPhase:
    """One validated phase with its model, state layout and input dependencies."""

    phase: Phase
    index: int
    previous_index: int | None
    bounds_s: tuple[float, float] | None
    model: DynamicsModel
    dynamics: DynamicsContext
    layout: StateLayout
    powered_kind: str | None
    minimum_duration_s: float = 0.1


def resolve_phase(
    phase: Phase,
    *,
    index: int,
    previous_index: int | None,
    bounds_s: tuple[float, float] | None,
    carries_mass: bool,
    tables: dict[str, ThirdBodyTable],
    minimum_duration_s: float = 0.1,
) -> ResolvedPhase:
    """Resolve model-specific decisions before seeding or constructing any ODE."""
    model = model_for_phase(phase)
    dynamics = DynamicsContext(
        phase, carries_mass, tuple(tables_for_phase(phase, tables)), sun_table_for_phase(phase, tables)
    )
    model.validate(dynamics)
    return ResolvedPhase(
        phase=phase,
        index=index,
        previous_index=previous_index,
        bounds_s=bounds_s,
        model=model,
        dynamics=dynamics,
        layout=model.state_layout(dynamics),
        powered_kind=phase_models.powered_phase_kind(phase),
        minimum_duration_s=minimum_duration_s,
    )


@dataclass(frozen=True, slots=True)
class ResolvedMission:
    """Per-solve inputs shared by phase construction, objectives and reporting."""

    mission: Mission
    phases: tuple[ResolvedPhase, ...]
    is_relative: bool
    cr3bp_system: CR3BPSystem | None
    cr3bp_dimensional: bool
    mu_m3ps2: float
    scaling: SolverScaling
    objectives: tuple[Objective, ...]
    third_body_tables: dict[str, ThirdBodyTable]
    solar_direction_tables: dict[int, SolarDirectionTable]


    @property
    def abs_bounds(self) -> list[tuple[float, float] | None]:
        return [phase.bounds_s for phase in self.phases]


def resolve_mission(
    mission: Mission, *, minimum_durations_s: tuple[float, ...] | None = None
) -> ResolvedMission:
    """Check model compatibility before constructing any ASSET phases."""
    mission = mission.with_defaults()
    phases = mission.phases

    _validate_phases(phases)
    mass_state_indices = phase_models.mass_state_phase_indices(phases)
    is_relative = any(phase_models.is_relative_phase(phase) for phase in phases)
    cr3bp_system = None
    cr3bp_dimensional = True
    if any(phase_models.cr3bp_model(phase) is not None for phase in phases):
        cr3bp_system, cr3bp_dimensional = _validate_cr3bp_phase_chain(phases)
    if is_relative:
        _validate_relative_phase_chain(phases)
    if any(constraint_compiler.orbital_element_constraints(phase) for phase in phases):
        if is_relative:
            raise ValueError(
                "Inertial orbital-element constraints are not valid in a relative frame."
            )
        if cr3bp_system is not None:
            raise ValueError(
                "Osculating two-body element constraints are not valid in a CR3BP frame."
            )

    objectives = resolve_objectives(mission.objectives, mission.w_time)

    abs_bounds = normalize_time_bounds(phases)
    dynamics = phases[0].dynamics
    if dynamics is None:
        raise ValueError(f"Phase {phases[0].name!r} is missing dynamics.")
    mu = cr3bp_system.total_mu_m3ps2 if cr3bp_system is not None else float(dynamics.mu_m3ps2)
    tables = build_third_body_tables(mission, phases, abs_bounds)
    indices = {id(phase): index for index, phase in enumerate(phases)}
    if minimum_durations_s is not None and len(minimum_durations_s) != len(phases):
        raise ValueError("Supply one minimum duration per phase.")
    resolved = []
    for index, phase in enumerate(phases):
        previous = indices[id(phase.previous)] if phase.previous is not None else None
        resolved.append(resolve_phase(
            phase, index=index, previous_index=previous, bounds_s=abs_bounds[index],
            carries_mass=index in mass_state_indices, tables=tables,
            minimum_duration_s=minimum_durations_s[index] if minimum_durations_s else 0.1,
        ))
    return ResolvedMission(
        mission=mission,
        phases=tuple(resolved),
        is_relative=is_relative,
        cr3bp_system=cr3bp_system,
        cr3bp_dimensional=cr3bp_dimensional,
        mu_m3ps2=mu,
        scaling=_mission_scaling(phases[0], phases[-1], abs_bounds[-1]),
        objectives=objectives,
        third_body_tables=tables,
        solar_direction_tables=build_solar_direction_tables(mission, phases, abs_bounds),
    )


def _validate_phases(phases: list[Phase]) -> None:
    """Check frame consistency, phase modes and supported seeding policies."""
    frames = {phase.dynamics.frame for phase in phases if phase.dynamics is not None}
    if len(frames) > 1:
        raise ValueError(
            "Composable missions currently require one coordinate frame across all phases. "
            "Add an explicit frame transformation before linking phases in different frames."
        )

    phase_models.validate_powered_phase_chain(phases)
    for phase in phases:
        if isinstance(phase.initial_guess, LowThrustQLawGuess) and (
            len(phases) != 1
            or phase_models.is_relative_phase(phase)
            or phase_models.cr3bp_model(phase) is not None
            or phase_models.powered_phase_kind(phase) != "low_thrust"
        ):
            raise ValueError("Q-law seeding requires a single inertial low_thrust phase.")

        if not phase_models.is_coast_like(phase) and not phase_models.is_powered_phase(phase):
            raise NotImplementedError(
                "Composable solver supports inertial/relative coast-like and finite-thrust phases. "
                f"Got mode={phase.mode!r}"
            )


def _mission_scaling(
    first: Phase, last: Phase, final_bounds: tuple[float, float] | None
) -> SolverScaling:
    """Use endpoint states or their boundary constraints to set characteristic units."""
    x0_for_units = (
        first.initial_state
        or constraint_compiler.state_boundary_value(
            constraint_compiler.get_state_constraint(first, "Front")
        )
        or constraint_compiler.state_boundary_value(
            constraint_compiler.get_state_constraint(first, "Back")
        )
    )
    xf_for_units = (
        last.final_state
        or constraint_compiler.state_boundary_value(
            constraint_compiler.get_state_constraint(last, "Back")
        )
        or constraint_compiler.state_boundary_value(
            constraint_compiler.get_state_constraint(last, "Front")
        )
    )

    if x0_for_units is None or xf_for_units is None:
        raise ValueError(
            "Composable mission needs boundary State information (x0 and xf) to choose scaling units."
        )

    mass_kg = 1.0
    if first.spacecraft is not None and not isinstance(first.spacecraft, str):
        mass_kg = float(first.spacecraft.initial_mass_kg) or 1.0
    return endpoint_scaling(
        x0_for_units,
        xf_for_units,
        final_bounds or (0.0, 10.0),
        mass_kg=mass_kg,
        scaling=first.dynamics.scaling,
    )


def _relative_formulation(phase: Phase) -> str | None:
    """Return the phase's normalized relative propagation formulation."""
    if phase_models.cwh_model(phase) is not None:
        return "cwh"
    model = phase_models.nonlinear_relative_model(phase)
    return model.propagation_mode.value if model is not None else None


def _validate_relative_phase_chain(phases: Sequence[Phase]) -> None:
    """Validate representation and chief-reference continuity across phases."""
    formulations = [_relative_formulation(phase) for phase in phases]
    if any(formulation is None for formulation in formulations):
        raise ValueError(
            "A composable mission cannot link relative and inertial phases "
            "without an explicit frame transform."
        )
    if len(set(formulations)) != 1:
        raise ValueError(
            "All linked relative phases must use the same propagation mode; "
            f"received {formulations}."
        )
    for index, phase in enumerate(phases[1:], start=1):
        if phase.previous is not phases[index - 1]:
            raise ValueError(
                "Relative phases must form one ordered chain using previous=; "
                f"phase {phase.name!r} does not reference {phases[index - 1].name!r}."
            )

    nonlinear_models = [phase_models.nonlinear_relative_model(phase) for phase in phases]
    if all(model is None for model in nonlinear_models):
        mean_motions = []
        for phase in phases:
            model = phase_models.cwh_model(phase)
            if model is not None:
                mean_motions.append(float(model.mean_motion_radps))
        if not np.allclose(mean_motions, mean_motions[0], rtol=1.0e-12, atol=0.0):
            raise ValueError("Linked CWH phases must use one chief mean motion")
        return

    reference = nonlinear_models[0]
    if reference is None:
        raise ValueError("Linked relative phases cannot mix CWH and nonlinear dynamics")
    for model in nonlinear_models[1:]:
        if model is None:
            raise ValueError("Linked relative phases cannot mix CWH and nonlinear dynamics")
        if model.central_body != reference.central_body:
            raise ValueError("Linked relative phases must use one central body")
        if not (
            np.allclose(
                model.chief_initial_state_eci.r_m,
                reference.chief_initial_state_eci.r_m,
            )
            and np.allclose(
                model.chief_initial_state_eci.v_mps,
                reference.chief_initial_state_eci.v_mps,
            )
        ):
            raise ValueError("Linked relative phases must use one chief reference state")


def _validate_cr3bp_phase_chain(
    phases: Sequence[Phase],
) -> tuple[CR3BPSystem, bool]:
    """Validate that every phase uses one CR3BP system and unit convention."""
    models = [phase_models.cr3bp_model(phase) for phase in phases]
    if any(model is None for model in models):
        raise ValueError(
            "A composable mission cannot link CR3BP and non-CR3BP phases "
            "without an explicit frame transformation."
        )
    system = models[0]
    if system is None:
        raise RuntimeError("CR3BP chain validation received no CR3BP model")
    if any(model != system for model in models[1:]):
        raise ValueError("Linked CR3BP phases must use one primary-secondary system")
    dimensional_modes = [phase_models.cr3bp_is_dimensional(phase) for phase in phases]
    if len(set(dimensional_modes)) != 1:
        raise ValueError(
            "Linked CR3BP phases must all use SI variables or all use canonical variables"
        )
    return system, dimensional_modes[0]
