"""Recognize mesh-time failures and prepare ASSET for one fixed-mesh retry."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

_NON_MONOTONIC_TIME_ALIASES = (
    "non monotonic time coordinates in lglinterptable",
    "non monotonic time coordinates",
    "duplicate time coordinates in lglinterptable",
    "duplicate time coordinates",
)


class AssetNonMonotonicTimeError(RuntimeError):
    """Raised when ASSET repeatedly fails with non-monotonic mesh time coordinates."""


def is_non_monotonic_time_error(error: BaseException | str) -> bool:
    """Return whether an ASSET error is the known non-monotonic time failure.

    ASSET can raise a hard exception when adaptive mesh refinement creates time
    coordinates that are not strictly increasing. The exact exception type is
    backend-dependent, so Octavian identifies this mode by the stable diagnostic
    text emitted by ASSET.
    """
    message = str(error).lower().replace("_", " ").replace("-", " ").replace(".", "")
    return any(alias in message for alias in _NON_MONOTONIC_TIME_ALIASES)


def disable_adaptive_mesh(ocp: Any, phases: Sequence[Any]) -> None:
    """Disable adaptive mesh on both the problem and its individual phases."""
    for target in (ocp, *phases):
        if hasattr(target, "setAdaptiveMesh"):
            target.setAdaptiveMesh(False)
