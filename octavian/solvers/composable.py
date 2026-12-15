"""Coordinate the compilation, ASSET solve and reporting of a composable mission."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .._asset import oc, require_asset, solve_with_standard_sequence
from ..objectives import resolve_objectives
from ..result import RendezvousResult
from .compiler import boundary_targets, burn_guessing, phase_compiler, result_extraction
from .compiler.initial_guesses import explicit_trajectory_guesses, initial_guesses
from .compiler.mission_context import prepare_mission
from .compiler.objective_compiler import apply_objectives
from .compiler.phase_assembly import build_phases
from .compiler.phase_links import apply_links
from .compiler.problem_setup import apply_phase_constraints, configure_problem
from .compiler.result_extraction import extract_result
from .options import SolverOptions

if TYPE_CHECKING:
    from ..mission import Mission


def solve_composable_mission(
    mission: Mission,
    *,
    options: SolverOptions | None = None,
) -> RendezvousResult:
    """Compile a mission, solve it once and report the returned trajectories."""
    require_asset("composable optimization solves")
    options = options or SolverOptions()
    context = prepare_mission(mission)
    guesses = initial_guesses(mission, context)
    phases = build_phases(mission, context, guesses)

    problem = oc.OptimalControlProblem()
    for phase in phases:
        problem.addPhase(phase.asset_phase)
    configure_problem(problem, phases, context, options)
    apply_phase_constraints(phases, context)
    apply_links(problem, phases, context)
    apply_objectives(phases, context)

    report = solve_with_standard_sequence(
        problem,
        phases=tuple(phase.asset_phase for phase in phases),
    )
    return extract_result(
        phases,
        context,
        report,
        guess_info=guesses.info,
        transcription_mode=options.transcription_mode,
        last_objective=float(getattr(problem.optimizer, "LastObjVal", np.nan)),
    )


# Private compatibility aliases keep existing internal imports and focused
# tests stable while implementation ownership moves into ``solvers.compiler``.
_build_guess_single_phase_low_thrust = burn_guessing.low_thrust_guess
_build_guess_three_phase_chemical_transfer = burn_guessing.burn_coast_burn_guesses
_explicit_boundary_velocity_target = boundary_targets.explicit_velocity_target
_explicit_trajectory_guesses = explicit_trajectory_guesses
_validated_convergence = result_extraction._validated_convergence
_PhaseBuild = phase_compiler.PhaseBuild
_augment_guess_for_powered_phase = phase_compiler.augment_powered_guess
_augment_guess_for_chemical_burn = phase_compiler.augment_chemical_burn_guess
_augment_guess_for_mass_coast = phase_compiler.augment_mass_coast_guess
_compile_phase_dimensions = phase_compiler.compile_phase_dimensions
_cr3bp_is_dimensional = phase_compiler.cr3bp_is_dimensional
_cwh_model = phase_compiler.cwh_model
_cr3bp_model = phase_compiler.cr3bp_model
_nonlinear_relative_model = phase_compiler.nonlinear_relative_model
_first_thruster = phase_compiler.first_thruster
_has_impulsive_var = phase_compiler.has_impulsive_variable
_is_coast_like = phase_compiler.is_coast_like
_make_asset_phase = phase_compiler.make_asset_phase
_mass_state_phase_indices = phase_compiler.mass_state_phase_indices
_ode_for_phase = phase_compiler.ode_for_phase
_phase_dimensions = phase_compiler.phase_dimensions
_phase_is_chemical_burn = phase_compiler.is_chemical_burn
_phase_is_powered = phase_compiler.is_powered_phase
_powered_phase_kind = phase_compiler.powered_phase_kind
_prepare_phase_guess = phase_compiler.prepare_phase_guess
_trajectory_rvt = phase_compiler.trajectory_rvt
_validate_chemical_burn_transfer = phase_compiler.validate_chemical_burn_transfer
_validate_powered_phase_chain = phase_compiler.validate_powered_phase_chain


def _objective_weights(mission: Mission) -> tuple[bool, float, bool, float]:
    """Return normalized delta-v and final-time objective switches and weights.

    Older mission scripts can still use ``Mission.w_time`` directly. Newer
    scripts can provide explicit objective declarations. This normalizer
    preserves the default delta-v objective while letting explicit objectives
    decide which costs are active and how they are weighted.
    """
    weights = resolve_objectives(mission.objectives, mission.w_time)
    return weights.minimize_dv, weights.dv_weight, weights.minimize_time, weights.time_weight


def _propellant_objective_weight(mission: Mission) -> float | None:
    """Return the propellant objective weight, or ``None`` when inactive."""
    return resolve_objectives(mission.objectives, mission.w_time).propellant_weight
