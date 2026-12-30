"""Boundary and link impulse costs in Cartesian and relative coordinates."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from .._asset import vf
from ..coordinates import StateLayout
from ..relative import RelativePropagationMode
from .base import Objective, ObjectiveContext

if TYPE_CHECKING:
    from ..solvers.compiler.phase_compiler import CompiledPhase


@dataclass(frozen=True, slots=True)
class MinimizeDeltaV(Objective):
    """Minimize the sum of the magnitudes of the declared impulses."""

    kind: str = field(default="delta_v", init=False)

    def apply(self, problem: Any, context: ObjectiveContext) -> None:
        from ..solvers.compiler.boundary_targets import departure_velocity, explicit_velocity_target
        from ..solvers.compiler.phase_links import predecessor
        from ..solvers.compiler.phase_models import has_impulsive_variable

        for current in context.phases:
            link = current.phase.link
            if (
                link is None
                or link.is_continuous()
                or not has_impulsive_variable(current.phase, "Front")
            ):
                continue
            previous = predecessor(current, context.phases)
            if previous is not None:
                _link_cost(problem, previous, current, self.weight, context)

        first, last = context.phases[0], context.phases[-1]
        if has_impulsive_variable(first.phase, "Front"):
            _velocity_cost(first, "Front", departure_velocity(first.phase), self.weight, context)
        if has_impulsive_variable(last.phase, "Back"):
            target = explicit_velocity_target(last.phase, "Back")
            if target is not None:
                _velocity_cost(last, "Back", target, self.weight, context)


def minimize_total_delta_v(weight: float = 1.0) -> MinimizeDeltaV:
    """Create a total delta-v objective.

    Args:
        weight: Scalar weight applied by the solver backend.

    Returns:
        A delta-v objective declaration.
    """
    return MinimizeDeltaV(weight=float(weight))


def _velocity_cost(
    build: CompiledPhase,
    where: str,
    target: np.ndarray,
    weight: float,
    context: ObjectiveContext,
) -> None:
    """Penalize the velocity jump in Cartesian or chief-relative coordinates."""
    from ..solvers.compiler import nonlinear_relative_compiler, phase_models

    model = phase_models.nonlinear_relative_model(build.phase)
    velocity_unit = context.scaling.velocity_mps
    if model is not None and model.propagation_mode is RelativePropagationMode.COUPLED_ECI:
        expressions = nonlinear_relative_compiler.relative_state_expressions(
            build.phase,
            context.third_body_tables,
            build.layout,
        )
        nonlinear_relative_compiler.add_velocity_objective(
            build.asset_phase,
            where,
            target,
            weight,
            velocity_unit,
            expressions,
        )
        return

    if not build.layout.has_state_group("velocity"):
        raise ValueError(
            "Impulsive delta-v objectives require a Cartesian RIC "
            "or coupled-ECI formulation, not relative elements."
        )
    velocity = vf.Arguments(3)
    jump = velocity - target if where == "Front" else target - velocity
    magnitude = vf.sqrt(jump.dot(jump))
    build.asset_phase.addStateObjective(
        where,
        weight * magnitude,
        list(build.layout.state_indices("velocity")),
        [],
        [],
        AutoScale=1.0 / velocity_unit,
    )


def _link_cost(
    ocp: Any,
    previous: CompiledPhase,
    current: CompiledPhase,
    weight: float,
    context: ObjectiveContext,
) -> None:
    """Penalize the difference between outgoing and incoming link velocities."""
    velocities = vf.Arguments(6)
    incoming = velocities.head(3)
    outgoing = velocities.segment(3, 3)
    jump = outgoing - incoming
    magnitude = vf.sqrt(jump.dot(jump))
    ocp.addLinkObjective(
        weight * magnitude,
        previous.asset_phase,
        "Back",
        list(_link_velocity_indices(previous.layout)),
        [],
        [],
        current.asset_phase,
        "Front",
        list(_link_velocity_indices(current.layout)),
        [],
        [],
        [],
        AutoScale=1.0 / context.scaling.velocity_mps,
    )


def _link_velocity_indices(layout: StateLayout) -> tuple[int, ...]:
    """Return velocity indices used to measure an impulsive phase link."""
    if layout.has_state_group("deputy_velocity"):
        return layout.state_indices("deputy_velocity")
    return layout.state_indices("velocity")
