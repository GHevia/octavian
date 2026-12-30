"""Run a compiled ASSET problem and extract the final iterate."""

from __future__ import annotations

import numpy as np

from .._asset import solve_with_standard_sequence
from ..compiler.mission import CompiledMission
from ..results import RendezvousResult
from ..results.extraction import extract_result


def solve_compiled_mission(compiled: CompiledMission) -> RendezvousResult:
    """Execute the same feasibility, optimization and recovery sequence for every input."""
    report = solve_with_standard_sequence(
        compiled.problem, phases=tuple(phase.asset_phase for phase in compiled.phases)
    )
    return extract_result(
        compiled.phases,
        compiled.resolved,
        report,
        guess_info=compiled.guess_info,
        transcription_mode=compiled.transcription_mode,
        last_objective=float(getattr(compiled.problem.optimizer, "LastObjVal", np.nan)),
    )
