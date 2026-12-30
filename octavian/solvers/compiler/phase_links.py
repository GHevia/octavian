"""Resolve predecessor identities and enforce state continuity between phases."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ...coordinates import StateLayout
from . import phase_models
from .phase_compiler import CompiledPhase


def predecessor(build: CompiledPhase, built: Sequence[CompiledPhase]) -> CompiledPhase | None:
    """Resolve the declared previous phase by identity, including terminal shells."""
    index = build.resolved.previous_index
    return built[index] if index is not None else None


def apply_links(ocp: Any, built: Sequence[CompiledPhase]) -> None:
    """Constrain each link."""
    for current in built:
        previous = predecessor(current, built)
        if previous is None:
            continue
        link = current.phase.link
        continuous = link is None or link.is_continuous()
        groups = link_groups(
            previous.layout,
            current.layout,
            continuous=continuous,
            relative=phase_models.is_relative_phase(current.phase),
        )
        ocp.addForwardLinkEqualCon(previous.asset_phase, current.asset_phase, groups)


def link_groups(
    previous_layout: StateLayout,
    current_layout: StateLayout,
    *,
    continuous: bool,
    relative: bool,
) -> list[str]:
    """Return ASSET state groups for one phase link."""
    previous_name = previous_layout.name
    current_name = current_layout.name
    if not relative:
        groups = ["R", "V", "t"] if continuous else ["R", "t"]
    elif previous_name.startswith("coupled_relative_eci") and current_name.startswith(
        "coupled_relative_eci"
    ):
        groups = (
            ["ChiefR", "ChiefV", "DeputyR", "DeputyV", "t"]
            if continuous
            else ["ChiefR", "ChiefV", "DeputyR", "t"]
        )
    elif previous_name == current_name == "coupled_relative_ric":
        groups = (
            ["ChiefR", "ChiefV", "R", "V", "t"] if continuous else ["ChiefR", "ChiefV", "R", "t"]
        )
    elif previous_name == current_name == "relative_cartesian":
        groups = ["R", "V", "t"] if continuous else ["R", "t"]
    elif previous_name == current_name and current_name.endswith("relative_elements"):
        if not continuous:
            raise ValueError("Relative-element phases support continuous links only")
        groups = ["ROE", "t"]
    else:
        raise ValueError(
            "Linked relative phases require compatible native state layouts; "
            f"received {previous_name!r} and {current_name!r}."
        )

    if previous_layout.has_state_group("mass") and current_layout.has_state_group("mass"):
        groups.insert(-1, "M")
    if previous_layout.has_state_group("attitude") and current_layout.has_state_group("attitude"):
        groups.insert(-1, "Attitude")
    return groups
