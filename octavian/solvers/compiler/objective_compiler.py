"""Compile impulsive, propellant and time costs with the mission scaling."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from ..._asset import vf
from ...coordinates import StateLayout
from ...relative import RelativePropagationMode
from . import (
    nonlinear_relative_compiler,
    phase_compiler,
)
from .boundary_targets import departure_velocity, explicit_velocity_target
from .mission_context import MissionContext
from .phase_compiler import PhaseBuild


def apply_objectives(built: Sequence[PhaseBuild], context: MissionContext) -> None:
    """Apply the end-of-chain propellant cost and the two mission boundary costs."""
    weights = context.weights
    propellant_weight = weights.propellant_weight
    # Powered propellant objective, applied once at the end of the mass chain.
    if propellant_weight is not None:
        final_powered = next(build for build in reversed(built) if build.is_powered)
        spacecraft = final_powered.ph.spacecraft
        if isinstance(spacecraft, str) or spacecraft is None:  # guarded by validation
            raise ValueError("A propellant objective requires a configured spacecraft.")
        final_powered.asset_phase.addValueObjective(
            "Back",
            final_powered.layout.state_indices("mass")[0],
            -float(propellant_weight) / max(float(spacecraft.initial_mass_kg), 1.0),
        )

    if weights.minimize_dv:
        first, last = built[0], built[-1]
        if phase_compiler.has_impulsive_variable(first.ph, "Front"):
            _velocity_cost(first, "Front", departure_velocity(first.ph), context)
        if phase_compiler.has_impulsive_variable(last.ph, "Back"):
            target = explicit_velocity_target(last.ph, "Back")
            if target is not None:
                _velocity_cost(last, "Back", target, context)

    if weights.time_weight != 0.0:
        final = built[-1]
        time = vf.Arguments(1).tolist()[0]
        final.asset_phase.addStateObjective(
            "Back",
            weights.time_weight * time,
            [final.layout.time_column],
            [],
            [],
            AutoScale=1.0 / context.scaling.time_s,
        )


def _velocity_cost(
    build: PhaseBuild,
    where: str,
    target: np.ndarray,
    context: MissionContext,
) -> None:
    """Penalize the velocity jump in Cartesian or chief-relative coordinates."""
    model = phase_compiler.nonlinear_relative_model(build.ph)
    weight = context.weights.dv_weight
    velocity_unit = context.scaling.velocity_mps
    if model is not None and model.propagation_mode is RelativePropagationMode.COUPLED_ECI:
        expressions = nonlinear_relative_compiler.relative_state_expressions(
            build.ph,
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


def apply_link_cost(
    ocp: Any,
    previous: PhaseBuild,
    current: PhaseBuild,
    context: MissionContext,
) -> None:
    """Penalize the difference between outgoing and incoming link velocities."""
    velocities = vf.Arguments(6)
    incoming = velocities.head(3)
    outgoing = velocities.segment(3, 3)
    jump = outgoing - incoming
    magnitude = vf.sqrt(jump.dot(jump))
    ocp.addLinkObjective(
        context.weights.dv_weight * magnitude,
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
