"""Mission runner and backend mapping logic."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from .models import RetryPolicy, RunPlan, SolveConfig, Stage
from .result import RendezvousResult
from .solution import AttemptLog, Solution
from .solvers import SolverOptions
from .solvers.composable import solve_composable_mission
from .solvers.preconfigured import solve as solve_preconfigured
from .solvers.rendezvous_adapter import (
    MissionBuildError,
    as_composable,
    requires_composable,
    to_spec,
)
from .specs import TwoImpulseFreeTimeSpec, TwoImpulsePreCoastSpec

if TYPE_CHECKING:
    from .mission import Mission


# Older callers import these two helpers from the runner.
_is_composable_mission = requires_composable
_mission_to_rendezvous_spec = to_spec


@dataclass(slots=True)
class MissionRunner:
    """Coordinate mission validation, backend selection, and retry behavior."""

    solve_options: SolverOptions
    solve_config: SolveConfig = field(default_factory=SolveConfig)
    plan: RunPlan = field(default_factory=RunPlan.default)
    retry: RetryPolicy = field(default_factory=RetryPolicy.default)

    def solve(self, mission: Mission) -> Solution:
        """Solve a mission through validation, staging, backend dispatch, and retry.

        Parameters
        ----------
        mission
            Mission to validate, compile, and solve.

        Returns
        -------
        Solution
            Solver result plus an attempt log describing each stage and retry.
        """
        mission = self._validated_copy(mission)
        backend = _select_backend(mission)
        attempt_logs: list[AttemptLog] = []
        last_error: str | None = None
        last_result: RendezvousResult | None = None

        for stage_index, stage in enumerate(self.plan.stages or [None]):
            stage_label = stage.name if stage is not None else "default"
            stage_problem = _build_stage_problem(mission, backend, stage)

            for attempt_index in range(1, self._max_attempts() + 1):
                result = None
                try:
                    result = _solve_stage_problem(stage_problem, self.solve_options)
                except Exception as exc:  # noqa: BLE001
                    last_result = None
                    last_error = str(exc)
                    attempt_logs.append(
                        AttemptLog(
                            stage=stage_label,
                            attempt=attempt_index,
                            status="fail",
                            message=last_error,
                        )
                    )
                    if not self._should_retry(attempt_index):
                        break
                    stage_problem = _retry_stage_problem(
                        stage_problem,
                        attempt_index,
                        last_error,
                    )
                    continue

                last_result = result
                if result.converged:
                    attempt_logs.append(
                        AttemptLog(stage=stage_label, attempt=attempt_index, status="ok")
                    )
                else:
                    last_error = "Solver did not converge"
                    attempt_logs.append(
                        AttemptLog(
                            stage=stage_label,
                            attempt=attempt_index,
                            status="fail",
                            message=last_error,
                        )
                    )
                solution = Solution(ok=bool(result.converged), result=result, attempts=attempt_logs)
                solution.info.update(
                    {
                        "stage": stage_label,
                        "stage_index": stage_index,
                        "mission_name": mission.name,
                        "initial_epoch": mission.initial_epoch,
                    }
                )
                if result.converged or not self.solve_config.raise_on_fail:
                    return solution
                if not self._should_retry(attempt_index):
                    break
                stage_problem = _retry_stage_problem(stage_problem, attempt_index, last_error)

        solution = Solution(
            ok=False,
            result=last_result,
            attempts=attempt_logs,
            last_error=last_error,
        )
        if self.solve_config.raise_on_fail:
            raise RuntimeError(solution.summary())
        return solution

    def _validated_copy(self, mission: Mission) -> Mission:
        """Validate the mission object before backend selection.

        Parameters
        ----------
        mission
            Candidate mission object.

        Raises
        ------
        TypeError
            If ``mission`` is not an Octavian ``Mission``.
        ValueError
            If mission-level validation fails.
        """
        from .mission import Mission

        if not isinstance(mission, Mission):
            raise TypeError("MissionRunner.solve expects a Mission.")
        return mission.with_defaults()

    def _max_attempts(self) -> int:
        """Return the configured maximum attempt count.

        Returns
        -------
        int
            At least one attempt.
        """
        configured_attempts = max(1, int(self.solve_config.max_attempts))
        if not self.retry.enabled:
            return configured_attempts
        retry_limited_attempts = max(1, 1 + int(self.retry.max_retries))
        return min(configured_attempts, retry_limited_attempts)

    def _should_retry(self, attempt_index: int) -> bool:
        """Return whether another attempt should be made.

        Parameters
        ----------
        attempt_index
            One-based attempt index that just finished.

        Returns
        -------
        bool
            Whether retry policy and solve config allow another attempt.
        """
        return bool(self.retry.enabled) and attempt_index < self._max_attempts()


@dataclass(frozen=True, slots=True)
class _StageProblem:
    """Backend input for one runner stage."""

    backend: str
    mission: Mission
    rendezvous_spec: TwoImpulseFreeTimeSpec | TwoImpulsePreCoastSpec | None = None


def _select_backend(mission: Mission) -> str:
    """Choose the solver backend for a mission.

    Parameters
    ----------
    mission
        Validated mission.

    Returns
    -------
    str
        ``"composable"`` or ``"rendezvous"``.
    """
    return "composable" if requires_composable(mission) else "rendezvous"


def _build_stage_problem(mission: Mission, backend: str, stage: Stage | None) -> _StageProblem:
    """Build the solver input for one stage.

    Parameters
    ----------
    mission
        Validated mission.
    backend
        Selected backend name.
    stage
        Stage configuration or ``None``.

    Returns
    -------
    _StageProblem
        Backend input for a single stage.
    """
    if backend == "composable":
        return _StageProblem(backend=backend, mission=as_composable(mission))

    rendezvous_spec = to_spec(mission)
    if stage is not None and stage.nsegs_scale:
        rendezvous_spec = _scale_mesh(rendezvous_spec, float(stage.nsegs_scale))
    return _StageProblem(backend=backend, mission=mission, rendezvous_spec=rendezvous_spec)


def _solve_stage_problem(problem: _StageProblem, options: SolverOptions):
    """Run the selected backend for one stage.

    Parameters
    ----------
    problem
        Stage-specific backend input.
    options
        Solver options.

    Returns
    -------
    RendezvousResult
        Backend result object.
    """
    if problem.backend == "composable":
        return solve_composable_mission(problem.mission, options=options)
    if problem.rendezvous_spec is None:
        raise MissionBuildError("Preconfigured backend requires a transfer specification.")
    return solve_preconfigured(problem.rendezvous_spec, options=options)


def _retry_stage_problem(problem: _StageProblem, attempt_index: int, message: str) -> _StageProblem:
    """Return adjusted stage input for the next retry.

    Parameters
    ----------
    problem
        Previous stage problem.
    attempt_index
        One-based failed attempt index.
    message
        Failure message from the previous attempt.

    Returns
    -------
    _StageProblem
        Updated problem for the next attempt.
    """
    if problem.rendezvous_spec is None:
        return problem
    return replace(
        problem,
        rendezvous_spec=_apply_simple_retry(problem.rendezvous_spec, attempt_index, message),
    )


def _scale_mesh(
    spec: TwoImpulseFreeTimeSpec | TwoImpulsePreCoastSpec,
    scale: float,
) -> TwoImpulseFreeTimeSpec | TwoImpulsePreCoastSpec:
    """Scale mesh counts for a rendezvous specification."""
    if scale <= 0:
        return spec
    if isinstance(spec, TwoImpulseFreeTimeSpec):
        return replace(spec, nsegs=max(10, int(spec.nsegs * scale)))
    return replace(
        spec,
        nsegs_transfer=max(10, int(spec.nsegs_transfer * scale)),
        nsegs_precoast=max(10, int(spec.nsegs_precoast * scale)),
    )


def _apply_simple_retry(
    spec: TwoImpulseFreeTimeSpec | TwoImpulsePreCoastSpec,
    attempt: int,
    message: str,
) -> TwoImpulseFreeTimeSpec | TwoImpulsePreCoastSpec:
    """Apply a conservative retry update to a preconfigured transfer spec.

    The runner retry layer works above ASSET compilation, so it can only adjust
    problem specifications. Mesh inconsistency messages reduce mesh density,
    convergence messages perturb free-time guesses, and generic failures expand
    the Lambert seed search grid. ASSET-internal mesh-time failures are handled
    lower down in `_asset.solve_with_standard_sequence`.
    """
    error_message = (message or "").lower()

    if "mesh" in error_message and "inconsistent" in error_message:
        if isinstance(spec, TwoImpulseFreeTimeSpec):
            return replace(spec, nsegs=max(20, spec.nsegs // 2))
        return replace(
            spec,
            nsegs_transfer=max(20, spec.nsegs_transfer // 2),
            nsegs_precoast=max(10, spec.nsegs_precoast // 2),
        )

    if ("did not converge" in error_message or "converge" in error_message) and isinstance(
        spec, TwoImpulseFreeTimeSpec
    ):
        tf_min_s, tf_max_s = spec.tf_bounds_s
        midpoint_time_s = 0.5 * (float(tf_min_s) + float(tf_max_s))
        tf_guess_s = (
            midpoint_time_s
            if (attempt % 2 == 1)
            else (0.75 * float(tf_max_s) + 0.25 * float(tf_min_s))
        )
        return replace(spec, tf_guess_s=tf_guess_s)

    return replace(spec, lambert_grid_size=int(spec.lambert_grid_size) + 20)
