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
    values = {}
    groups = []
    for target in (first, second):
        if isinstance(target, Position):
            requested = ("R",)
            position = target.r_m
        else:
            requested = target.groups
            position = target.x.r_m
        for group in requested:
            name = "t" if group == "time" else group
            if name not in groups:
                groups.append(name)
            if name not in ("R", "V"):
                continue
            value = position if name == "R" else target.x.v_mps
            if name in values and not np.array_equal(values[name], value):
                raise ValueError(f"Conflicting {name} targets at {target.where}.")
            values[name] = value
    if isinstance(first, Position) and isinstance(second, Position):
        return first
    # Retain unconstrained components as seed anchors.
    reference = first.x if isinstance(first, State) else second.x
    state = BoundaryState(values.get("R", reference.r_m), values.get("V", reference.v_mps))
    return State(x=state, where=first.where, groups=tuple(groups))
