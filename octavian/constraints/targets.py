"""Combine repeated Cartesian targets without losing independent constraints."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..specs import BoundaryState
from .base import Constraint
from .cartesian import Position, State


def merge_boundary_targets(declarations: Sequence[Constraint]) -> list[Constraint]:
    """Keep one equality per boundary group, preserving the first target's position."""
    merged: list[Constraint] = []
    indices: dict[str, int] = {}
    for target in declarations:
        # Subclasses may implement different equations and must keep their own apply().
        if type(target) not in (State, Position) or target.where == "Path":
            merged.append(target)
            continue
        index = indices.get(target.where)
        if index is None:
            indices[target.where] = len(merged)
            merged.append(target)
        else:
            merged[index] = _merge_target(merged[index], target)
    return merged


def _merge_target(first: State | Position, second: State | Position) -> State | Position:
    """Combine partial states and reject incompatible position or velocity requests."""
    values: dict[str, np.ndarray] = {}
    groups: list[str] = []
    reference = None
    for target in (first, second):
        if isinstance(target, Position):
            requested = ("R",)
            components = {"R": target.value}
        else:
            if reference is None:
                reference = target.x
            requested = target.groups
            components = {"R": target.x.r_m, "V": target.x.v_mps}

        for group in requested:
            name = "t" if group == "time" else group
            if name not in groups:
                groups.append(name)
            if name not in components:
                continue
            value = components[name]
            if name in values and not np.array_equal(values[name], value):
                raise ValueError(f"Conflicting {name} targets at {target.where}.")
            values[name] = value

    if reference is None:
        return first
    # Retain unconstrained components as seed anchors.
    state = BoundaryState(values.get("R", reference.r_m), values.get("V", reference.v_mps))
    return State(x=state, where=first.where, groups=tuple(groups))
