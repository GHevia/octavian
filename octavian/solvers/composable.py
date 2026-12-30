"""The shared numerical workflow for mission scripts, files and transfer specs."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..compiler import ResolvedMission, compile_mission, resolve_mission
from ..compiler.guesses.initial_guesses import initial_guesses
from ..results import RendezvousResult
from ..results.extraction import extract_result
from .asset import solve_problem
from .options import SolverOptions

if TYPE_CHECKING:
    from ..mission import Mission


def solve_composable_mission(
    mission: Mission, *, options: SolverOptions | None = None
) -> RendezvousResult:
    """Solve a mission once, without runner stages or retries."""
    return solve_resolved_mission(resolve_mission(mission), options or mission.solver_options)


def solve_resolved_mission(
    resolved: ResolvedMission, options: SolverOptions, *, tf_guess_s: float | None = None
) -> RendezvousResult:
    """Create a fresh ASSET problem for one attempt using the resolved declarations."""
    guesses = initial_guesses(resolved, tf_guess_s=tf_guess_s)
    compiled = compile_mission(resolved, options, guesses=guesses)
    report = solve_problem(compiled)
    return extract_result(compiled, report)
