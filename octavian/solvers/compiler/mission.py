"""Turn validated mission inputs into one configured ASSET problem."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..._asset import oc, require_asset
from ...objectives import ObjectiveContext
from ..options import SolverOptions
from .initial_guesses import GuessInfo, PhaseGuesses, initial_guesses
from .mission_context import ResolvedMission
from .phase_assembly import build_phases
from .phase_compiler import CompiledPhase
from .phase_links import apply_links
from .problem_setup import apply_phase_constraints, configure_problem


@dataclass(frozen=True, slots=True)
class CompiledMission:
    """A complete optimization problem ready to run or inspect."""

    problem: Any
    phases: list[CompiledPhase]
    resolved: ResolvedMission
    guess_info: GuessInfo
    transcription_mode: str


def compile_mission(
    resolved: ResolvedMission,
    options: SolverOptions,
    *,
    guesses: PhaseGuesses | None = None,
) -> CompiledMission:
    """Compile constraints and costs once for all mission entry points."""
    require_asset("optimization solves")
    if guesses is None:
        guesses = initial_guesses(resolved.mission, resolved)
    phases = build_phases(resolved.mission, resolved, guesses)

    problem = oc.OptimalControlProblem()
    for phase in phases:
        problem.addPhase(phase.asset_phase)
    configure_problem(problem, phases, resolved, options)
    apply_phase_constraints(phases, resolved)
    apply_links(problem, phases)

    context = ObjectiveContext(phases, resolved.scaling, resolved.third_body_tables)
    for objective in resolved.objectives:
        objective.apply(problem, context)
    return CompiledMission(problem, phases, resolved, guesses.info, options.transcription_mode)
