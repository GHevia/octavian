"""Execute the ASSET solve sequence and retain the optimization iterate."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from time import perf_counter
from typing import TYPE_CHECKING, Any

import numpy as np

from .recovery import AssetNonMonotonicTimeError, disable_adaptive_mesh, is_non_monotonic_time_error

if TYPE_CHECKING:
    from ..compiler.mission import CompiledMission


@dataclass(frozen=True)
class AssetSolveReport:
    """Separate solver stages and preserve the optimization iterate's duals.

    Feasibility accepts ASSET's CONVERGED and ACCEPTABLE flags. Optimality is
    established only by CONVERGED from optimize(), before any recovery solve.
    Costates and trajectories are snapshots of that same optimization iterate.
    """

    stages: tuple[dict[str, Any], ...]
    optimization_phases: tuple[dict[str, Any], ...]
    mesh_converged: bool | None

    @property
    def feasible(self) -> bool:
        return self.stages[-1]["flag"] in {"CONVERGED", "ACCEPTABLE"}

    @property
    def optimality_converged(self) -> bool:
        return any(
            stage["stage"] == "optimize" and stage["flag"] == "CONVERGED" for stage in self.stages
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "feasible": self.feasible,
            "optimality_converged": self.optimality_converged,
            "mesh_converged": self.mesh_converged,
            "stages": list(self.stages),
        }


def solve_problem(compiled: CompiledMission) -> AssetSolveReport:
    """Run feasibility, optimization and any necessary recovery."""
    return solve_with_standard_sequence(
        compiled.problem, phases=tuple(phase.asset_phase for phase in compiled.phases)
    )


def solve_with_standard_sequence(
    ocp: Any, *, phases: Sequence[Any] = (), retry_non_monotonic_time: bool = True
) -> AssetSolveReport:
    """Retry only the known time-coordinate failure during mesh refinement."""
    try:
        return _run_sequence(ocp, phases, "standard")
    except Exception as exc:  # ASSET's exception type varies by backend.
        if not retry_non_monotonic_time or not is_non_monotonic_time_error(exc):
            raise
        first_error = str(exc)

    disable_adaptive_mesh(ocp, phases)
    try:
        return _run_sequence(ocp, phases, "retry_without_adaptive_mesh")
    except Exception as exc:
        if not is_non_monotonic_time_error(exc):
            raise
        raise AssetNonMonotonicTimeError(
            "ASSET encountered non-monotonic time coordinates even with adaptive mesh disabled. "
            "Try a coarser mesh, wider time bounds, or a simpler initial guess.\n"
            f"standard: {first_error}\nretry_without_adaptive_mesh: {exc}"
        ) from exc


def _run_sequence(ocp: Any, phases: Sequence[Any], attempt: str) -> AssetSolveReport:
    """Solve for feasibility, optimize, then recover feasibility if needed."""
    started = perf_counter()
    feasibility = ocp.solve()
    stages = [_stage_report(ocp, "solve", feasibility, started, attempt)]

    started = perf_counter()
    optimum = ocp.optimize()
    stages.append(_stage_report(ocp, "optimize", optimum, started, attempt))
    snapshots = tuple(_phase_snapshot(phase) for phase in phases)

    # All ASSET flags are truthy, including DIVERGING.
    if optimum.name != "CONVERGED":
        started = perf_counter()
        recovered = ocp.solve()
        stages.append(_stage_report(ocp, "recover", recovered, started, attempt))

    mesh_converged = bool(ocp.MeshConverged) if getattr(ocp, "AdaptiveMesh", False) else None
    return AssetSolveReport(tuple(stages), snapshots, mesh_converged)


def _stage_report(ocp: Any, stage: str, flag: Any, started: float, attempt: str) -> dict[str, Any]:
    """Read the optimizer values before the next call overwrites them."""
    return {
        "stage": stage,
        "flag": flag.name,
        "iterations": int(ocp.optimizer.LastIterNum),
        "objective": float(ocp.optimizer.LastObjVal),
        "elapsed_s": perf_counter() - started,
        "attempt": attempt,
    }


def _phase_snapshot(phase: Any) -> dict[str, Any]:
    snapshot = {"trajectory": np.asarray(phase.returnTraj(), dtype=float).tolist()}
    for name, method in (("costates", "returnCostateTraj"), ("defects", "returnTrajError")):
        try:
            snapshot[name] = np.asarray(getattr(phase, method)(), dtype=float).tolist()
        except (AttributeError, RuntimeError, ValueError) as exc:
            snapshot[name] = None
            snapshot[f"{name}_error"] = str(exc)
    return snapshot
