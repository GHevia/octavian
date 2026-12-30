"""Coordinate stages and retries over one resolved mission."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from ..compiler.resolution import ResolvedMission, resolve_mission
from ..models import RetryPolicy, RunPlan, SolveConfig, Stage
from ..results import AttemptLog, RendezvousResult, Solution
from .composable import solve_resolved_mission
from .options import SolverOptions

if TYPE_CHECKING:
    from ..mission import Mission


@dataclass(slots=True)
class MissionRunner:
    """Resolve mission inputs and coordinate numerical stages and retries."""

    solve_options: SolverOptions
    solve_config: SolveConfig = field(default_factory=SolveConfig)
    plan: RunPlan = field(default_factory=RunPlan.default)
    retry: RetryPolicy = field(default_factory=RetryPolicy.default)

    def solve(self, mission: Mission) -> Solution:
        """Resolve once, then log each attempt with its stage and outcome."""
        from ..mission import Mission

        if not isinstance(mission, Mission):
            raise TypeError("MissionRunner.solve expects a Mission.")
        resolved = resolve_mission(mission)
        max_attempts = self._max_attempts()
        attempt_logs: list[AttemptLog] = []
        last_error: str | None = None
        last_result: RendezvousResult | None = None

        for stage_index, stage in enumerate(self.plan.stages or [None]):
            stage_label = stage.name if stage is not None else "default"
            current = _stage_settings(resolved, stage)
            tf_guess_s = None

            for attempt_index in range(1, max_attempts + 1):
                try:
                    last_result = solve_resolved_mission(
                        current, self.solve_options, tf_guess_s=tf_guess_s
                    )
                except Exception as exc:  # Record backend errors for the caller and retry policy.
                    last_result = None
                    last_error = str(exc)
                else:
                    last_error = None if last_result.converged else "Solver did not converge"

                converged = last_result is not None and last_result.converged
                attempt_logs.append(
                    AttemptLog(
                        stage=stage_label,
                        attempt=attempt_index,
                        status="ok" if converged else "fail",
                        message=last_error or "",
                    )
                )
                if last_result is not None and (converged or not self.solve_config.raise_on_fail):
                    return Solution(
                        ok=bool(converged),
                        result=last_result,
                        attempts=attempt_logs,
                        info={
                            "stage": stage_label,
                            "stage_index": stage_index,
                            "mission_name": mission.name,
                            "initial_epoch": mission.initial_epoch,
                        },
                    )
                if attempt_index < max_attempts:
                    current, tf_guess_s = _retry_settings(current, attempt_index, last_error or "")

        solution = Solution(
            ok=False,
            result=last_result,
            attempts=attempt_logs,
            last_error=last_error,
        )
        if self.solve_config.raise_on_fail:
            raise RuntimeError(solution.summary())
        return solution

    def _max_attempts(self) -> int:
        """Count the first attempt and any retries allowed by both settings."""
        if not self.retry.enabled:
            return 1
        configured = int(self.solve_config.max_attempts)
        allowed = 1 + int(self.retry.max_retries)
        return max(1, min(configured, allowed))


def _stage_settings(resolved: ResolvedMission, stage: Stage | None) -> ResolvedMission:
    """Scale only the mesh, keeping the validated phases and sampled tables."""
    if stage is None or stage.nsegs_scale is None or stage.nsegs_scale <= 0:
        return resolved
    mission = resolved.mission
    settings = replace(
        mission,
        mesh_nsegs_transfer=max(10, int(mission.mesh_nsegs_transfer * stage.nsegs_scale)),
        mesh_nsegs_precoast=max(10, int(mission.mesh_nsegs_precoast * stage.nsegs_scale)),
    )
    return replace(resolved, mission=settings)


def _retry_settings(
    resolved: ResolvedMission, attempt: int, message: str
) -> tuple[ResolvedMission, float | None]:
    """Adjust numerical inputs for a fresh attempt without changing mission semantics."""
    mission = resolved.mission
    error = message.lower()
    if "mesh" in error and "inconsistent" in error:
        settings = replace(
            mission,
            mesh_nsegs_transfer=max(20, mission.mesh_nsegs_transfer // 2),
            mesh_nsegs_precoast=max(10, mission.mesh_nsegs_precoast // 2),
        )
        return replace(resolved, mission=settings), None
    if "converge" in error and len(resolved.phases) == 1:
        bounds = resolved.phases[0].bounds_s
        if bounds is not None:
            lower, upper = bounds
            fraction = 0.5 if attempt % 2 else 0.75
            return resolved, lower + fraction * (upper - lower)
    settings = replace(mission, lambert_grid_size=mission.lambert_grid_size + 20)
    return replace(resolved, mission=settings), None
