"""ASSET imports and compatibility helpers for building problems."""

from __future__ import annotations

from typing import Any

import numpy as np

try:
    import asset_asrl as ast  # type: ignore
except Exception:  # pragma: no cover
    ast = None  # type: ignore

if ast is not None:  # pragma: no cover
    vf = ast.VectorFunctions
    oc = ast.OptimalControl
    Tmodes = oc.TranscriptionModes
else:  # pragma: no cover
    vf = None  # type: ignore
    oc = None  # type: ignore
    Tmodes = None  # type: ignore


def require_asset(feature: str = "ASSET-backed solves") -> None:
    """Raise a clear error when ASSET is unavailable.

    Parameters
    ----------
    feature
        User-facing feature name that needs ASSET.

    Raises
    ------
    RuntimeError
        If ``asset_asrl`` could not be imported.
    """
    if ast is None:
        raise RuntimeError(
            f"asset_asrl is required for {feature}. "
            "Install it and its compiled dependencies before calling this API."
        )


def add_back_time_bound(asset_phase: Any, state_dim: int, lower_s: float, upper_s: float) -> None:
    """Apply an ASSET back-bound on phase time.

    Parameters
    ----------
    asset_phase
        ASSET phase object.
    state_dim
        State dimension of the phase. Kept for call-site readability and future
        backend adapters.
    lower_s
        Lower bound on back time in seconds.
    upper_s
        Upper bound on back time in seconds.
    """
    del state_dim
    asset_phase.addLUVarBound("Back", "time", float(lower_s), float(upper_s))


def fix_front_time(asset_phase: Any, time_s: float = 0.0) -> None:
    """Fix the phase front time using the semantic ASSET time variable.

    Parameters
    ----------
    asset_phase
        ASSET phase object.
    time_s
        Boundary time in seconds.
    """
    asset_phase.addBoundaryValue("Front", ["t"], np.asarray([float(time_s)], dtype=float))


def set_ocp_threads(ocp: Any, threads: tuple[int, int] | None) -> None:
    """Apply ASSET OCP threading controls when requested.

    Parameters
    ----------
    ocp
        ASSET optimal-control problem.
    threads
        Optional ``(optimizer_threads, mesh_threads)`` pair passed to
        ``ocp.setThreads``. Use ``(1, 1)`` for deterministic test solves.
    """
    if threads is None:
        return

    if len(threads) != 2:
        raise ValueError("asset_threads must be a two-item tuple, such as (1, 1).")

    optimizer_threads, mesh_threads = (int(threads[0]), int(threads[1]))
    if optimizer_threads < 1 or mesh_threads < 1:
        raise ValueError("asset_threads values must both be positive integers.")

    setter = getattr(ocp, "setThreads", None)
    if setter is None:
        raise RuntimeError("This ASSET OCP object does not expose setThreads().")
    setter(optimizer_threads, mesh_threads)


def configure_optimizer(optimizer: Any, options: Any) -> None:
    """Apply shared iteration limits, tolerances, and output settings."""
    optimizer.PrintLevel = int(options.print_level)
    optimizer.MaxLSIters = int(options.max_ls_iters)
    optimizer.MaxIters = options.max_iterations
    optimizer.KKTtol = options.optimality_tolerance
    optimizer.EContol = options.feasibility_tolerance
    optimizer.IContol = options.feasibility_tolerance
    optimizer.Bartol = options.feasibility_tolerance
    optimizer.set_QPOrderingMode(str(options.qp_ordering_mode))
