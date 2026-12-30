"""Public entry point for compiling and solving a mission directly."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..result import RendezvousResult
from .asset import solve_compiled_mission
from .compiler.mission import compile_mission
from .compiler.mission_context import resolve_mission
from .options import SolverOptions

if TYPE_CHECKING:
    from ..mission import Mission


def solve_composable_mission(
    mission: Mission,
    *,
    options: SolverOptions | None = None,
) -> RendezvousResult:
    """Resolve a mission, compile a fresh ASSET problem and solve it once."""
    resolved = resolve_mission(mission)
    compiled = compile_mission(resolved, options or mission.solver_options)
    return solve_compiled_mission(compiled)
