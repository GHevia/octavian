"""Resolve predecessor identities and enforce state continuity between phases."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ..coordinates import StateLayout
from ..dynamics import formulations
from .phase import CompiledPhase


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
            relative=formulations.is_relative_phase(current.phase),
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
    if relative and _relative_groups(previous_layout) != _relative_groups(current_layout):
        raise ValueError(
            "Linked relative phases require compatible native state layouts. "
            f"Received {previous_layout.name!r} and {current_layout.name!r}."
        )
    if current_layout.has_state_group("relative_elements"):
        if not continuous:
            raise ValueError("Relative-element phases support continuous links only")
        groups = ["ROE"]
    else:
        groups = []
        if current_layout.has_state_group("chief_position"):
            groups.extend(["ChiefR", "ChiefV"])
        deputy = current_layout.has_state_group("deputy_position")
        groups.append("DeputyR" if deputy else "R")
        if continuous:
            groups.append("DeputyV" if deputy else "V")

    previous_links = {name.strip().lower(): asset for name, asset in previous_layout.linked_states}
    for group, asset_name in current_layout.linked_states:
        group = group.strip().lower()
        if group not in previous_links:
            continue
        previous_size = len(previous_layout.state_indices(group))
        current_size = len(current_layout.state_indices(group))
        if previous_links[group] != asset_name or previous_size != current_size:
            raise ValueError(f"Incompatible state group {group!r} across linked phases")
        groups.append(asset_name)
    return [*groups, "t"]


def _relative_groups(layout: StateLayout) -> tuple[str, ...]:
    """Distinguish relative coordinates independently of propulsion and controls."""
    if layout.has_state_group("relative_elements"):
        return layout.state_names
    return tuple(
        name
        for name in ("chief_position", "deputy_position", "position")
        if layout.has_state_group(name)
    )
