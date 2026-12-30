"""Execute an already compiled ASSET problem."""

from .._asset import AssetSolveReport, solve_with_standard_sequence
from ..compiler.mission import CompiledMission


def solve_problem(compiled: CompiledMission) -> AssetSolveReport:
    """Run feasibility, optimization and any necessary recovery."""
    return solve_with_standard_sequence(
        compiled.problem, phases=tuple(phase.asset_phase for phase in compiled.phases)
    )
