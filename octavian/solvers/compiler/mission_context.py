"""Validate a phase chain and resolve the shared inputs for one solve."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ...astro.units import endpoint_scaling
from ...cislunar import CR3BPSystem
from ...coordinates import SolverScaling
from ...dynamics import ThirdBodyTable
from ...guesses import LowThrustQLawGuess
from ...objectives import ObjectiveWeights, resolve_objectives
from ...phase import Phase
from ...relative import SolarDirectionTable
from ...time import normalize_time_bounds
from .. import constraint_compiler
from ..relative_environment import build_solar_direction_tables
from ..third_bodies import build_third_body_tables
from . import phase_compiler

if TYPE_CHECKING:  # pragma: no cover
    from ...mission import Mission


@dataclass(frozen=True, slots=True)
class MissionContext:
    """Per-solve inputs shared by phase construction, objectives and reporting."""

    phases: list[Phase]
    abs_bounds: list[tuple[float, float] | None]
    mass_state_indices: set[int]
    is_relative: bool
    cr3bp_system: CR3BPSystem | None
    cr3bp_dimensional: bool
    mu_m3ps2: float
    scaling: SolverScaling
    weights: ObjectiveWeights
    third_body_tables: dict[str, ThirdBodyTable]
    solar_direction_tables: dict[int, SolarDirectionTable]


def prepare_mission(mission: Mission) -> MissionContext:
    """Check model compatibility before constructing any ASSET phases."""
    phases = list(mission.phases)
    if not phases:
        raise ValueError("Mission has no phases")

    _validate_phases(phases)
    mass_state_indices = phase_compiler.mass_state_phase_indices(phases)
    is_relative = any(phase_compiler.is_relative_phase(phase) for phase in phases)
    cr3bp_system = None
    cr3bp_dimensional = True
    if any(phase_compiler.cr3bp_model(phase) is not None for phase in phases):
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

    weights = resolve_objectives(mission.objectives, mission.w_time)
    if weights.propellant_weight is not None and not mass_state_indices:
        raise ValueError("A propellant objective requires at least one powered phase.")

    abs_bounds = normalize_time_bounds(phases)
    dynamics = phases[0].dynamics
    if dynamics is None:
        raise ValueError(f"Phase {phases[0].name!r} is missing dynamics.")
    mu = cr3bp_system.total_mu_m3ps2 if cr3bp_system is not None else float(dynamics.mu_m3ps2)
    return MissionContext(
        phases=phases,
        abs_bounds=abs_bounds,
        mass_state_indices=mass_state_indices,
        is_relative=is_relative,
        cr3bp_system=cr3bp_system,
        cr3bp_dimensional=cr3bp_dimensional,
        mu_m3ps2=mu,
        scaling=_mission_scaling(phases[0], phases[-1], abs_bounds[-1]),
        weights=weights,
        third_body_tables=build_third_body_tables(mission, phases, abs_bounds),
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

    phase_compiler.validate_powered_phase_chain(phases)
    for phase in phases:
        if isinstance(phase.initial_guess, LowThrustQLawGuess) and (
            len(phases) != 1
            or phase_compiler.is_relative_phase(phase)
            or phase_compiler.cr3bp_model(phase) is not None
            or phase_compiler.powered_phase_kind(phase) != "low_thrust"
        ):
            raise ValueError("Q-law seeding requires a single inertial low_thrust phase.")

        if not phase_compiler.is_coast_like(phase) and not phase_compiler.is_powered_phase(phase):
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
    if phase_compiler.cwh_model(phase) is not None:
        return "cwh"
    model = phase_compiler.nonlinear_relative_model(phase)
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

    nonlinear_models = [phase_compiler.nonlinear_relative_model(phase) for phase in phases]
    if all(model is None for model in nonlinear_models):
        mean_motions = []
        for phase in phases:
            model = phase_compiler.cwh_model(phase)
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
    models = [phase_compiler.cr3bp_model(phase) for phase in phases]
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
    dimensional_modes = [phase_compiler.cr3bp_is_dimensional(phase) for phase in phases]
    if len(set(dimensional_modes)) != 1:
        raise ValueError(
            "Linked CR3BP phases must all use SI variables or all use canonical variables"
        )
    return system, dimensional_modes[0]
