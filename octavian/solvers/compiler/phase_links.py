"""Resolve predecessor identities and enforce state continuity between phases."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ...coordinates import StateLayout
from . import phase_compiler
from .mission_context import MissionContext
from .objective_compiler import apply_link_cost
from .phase_compiler import PhaseBuild


def predecessor(build: PhaseBuild, built: Sequence[PhaseBuild]) -> PhaseBuild | None:
    """Resolve the declared previous phase by identity, including terminal shells."""
    previous = build.ph.previous
    if previous is None:
        return None
    for candidate in built:
        if candidate.ph is previous:
            return candidate
    raise ValueError(f"Phase {build.ph.name!r} references previous phase not in mission.")


def apply_links(ocp: Any, built: Sequence[PhaseBuild], context: MissionContext) -> None:
    """Constrain each link and add a cost for a declared front impulse."""
    for current in built:
        previous = predecessor(current, built)
        if previous is None:
            continue
        link = current.ph.link
        continuous = link is None or link.is_continuous()
        groups = link_groups(
            previous.layout,
            current.layout,
            continuous=continuous,
            relative=phase_compiler.is_relative_phase(current.ph),
        )
        ocp.addForwardLinkEqualCon(previous.asset_phase, current.asset_phase, groups)
        if (
            not continuous
            and context.weights.minimize_dv
            and phase_compiler.has_impulsive_variable(current.ph, "Front")
        ):
            apply_link_cost(ocp, previous, current, context)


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
