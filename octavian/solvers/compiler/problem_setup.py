"""Apply units, mesh settings, and per-phase boundary and path constraints."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from ..._asset import (
    add_back_time_bound,
    configure_optimizer,
    fix_front_time,
    set_ocp_threads,
    vf,
)
from ...coordinates import SolverScaling
from ...relative import RelativePropagationMode
from .. import constraint_compiler
from ..options import SolverOptions
from ..third_bodies import (
    sun_table_for_phase,
    tables_for_phase,
)
from . import (
    nonlinear_relative_compiler,
    phase_compiler,
    phase_models,
)
from .mission_context import ResolvedMission
from .phase_compiler import CompiledPhase


def configure_problem(
    ocp: Any,
    built: Sequence[CompiledPhase],
    context: ResolvedMission,
    options: SolverOptions,
) -> None:
    """Set solver options and select the mesh strategy before adding constraints."""
    third_body_tables = context.third_body_tables
    configure_optimizer(ocp.optimizer, options)
    set_ocp_threads(ocp, options.asset_threads)
    nonlinear_ephemeris_phase = any(
        phase_models.nonlinear_relative_model(build.phase) is not None
        and bool(
            tables_for_phase(build.phase, third_body_tables)
            or sun_table_for_phase(build.phase, third_body_tables)
        )
        for build in built
    )
    adaptive_mesh_enabled = bool(options.enable_adaptive_mesh and not nonlinear_ephemeris_phase)

    for build in built:
        if options.transcription_mode != "LGL3":
            build.asset_phase.switchTranscriptionMode(options.transcription_mode)
        build.asset_phase.setAutoScaling(bool(options.enable_auto_scaling))

        _set_units(build, context.scaling)
        build.asset_phase.setAdaptiveMesh(
            bool(adaptive_mesh_enabled and build.enable_adaptive_mesh)
        )

    ocp.setAutoScaling(True, True)
    ocp.setAdaptiveMesh(adaptive_mesh_enabled)
    ocp.PrintMeshInfo = False


def _set_units(build: CompiledPhase, solver_scaling: SolverScaling) -> None:
    """Use absolute chief scales and relative scales for their respective states."""
    r_unit = solver_scaling.length_m
    v_unit = solver_scaling.velocity_mps
    t_unit = solver_scaling.time_s
    nonlinear_model = phase_models.nonlinear_relative_model(build.phase)
    if nonlinear_model is not None:
        chief = nonlinear_model.chief_initial_state_eci
        absolute_position_unit_m = float(np.linalg.norm(chief.r_m))
        absolute_velocity_unit_mps = float(np.linalg.norm(chief.v_mps))
        if nonlinear_model.propagation_mode is RelativePropagationMode.COUPLED_ECI:
            coupled_units = {
                "ChiefR": absolute_position_unit_m,
                "ChiefV": absolute_velocity_unit_mps,
                "DeputyR": absolute_position_unit_m,
                "DeputyV": absolute_velocity_unit_mps,
                "t": t_unit,
            }
            if build.layout.has_state_group("mass"):
                coupled_units["M"] = solver_scaling.mass_kg
            build.asset_phase.setUnits(**coupled_units)
        elif nonlinear_model.propagation_mode is RelativePropagationMode.COUPLED_RIC:
            build.asset_phase.setUnits(
                ChiefR=absolute_position_unit_m,
                ChiefV=absolute_velocity_unit_mps,
                R=r_unit,
                V=v_unit,
                t=t_unit,
            )
        elif nonlinear_model.propagation_mode is RelativePropagationMode.NONLINEAR_RIC:
            build.asset_phase.setUnits(R=r_unit, V=v_unit, t=t_unit)
        else:
            build.asset_phase.setUnits(ROE=1.0, t=t_unit)
    elif build.layout.has_state_group("mass"):
        mass_units = {
            "R": r_unit,
            "V": v_unit,
            "M": solver_scaling.mass_kg,
            "t": t_unit,
        }
        build.asset_phase.setUnits(**mass_units)
    else:
        build.asset_phase.setUnits(R=r_unit, V=v_unit, t=t_unit)


def apply_phase_constraints(built: Sequence[CompiledPhase], context: ResolvedMission) -> None:
    """Prepare interpolation tables once and apply each phase's declarations."""
    solar_direction_tables = context.solar_direction_tables
    third_body_tables = context.third_body_tables
    asset_solar_direction_tables = {
        index: vf.InterpTable1D(
            table.times_s,
            table.directions_ric,
            axis=0,
            kind="cubic",
        )
        for index, table in solar_direction_tables.items()
    }
    asset_solar_position_tables = {
        index: vf.InterpTable1D(
            table.times_s,
            table.sun_positions_eci_m,
            axis=0,
            kind="cubic",
        )
        for index, table in solar_direction_tables.items()
        if table.sun_positions_eci_m is not None
    }

    for build in built:
        phase = build.constraint_override or build.phase
        _apply_initial_conditions(build, built)
        _apply_time_bounds(build)
        nonlinear_model = phase_models.nonlinear_relative_model(phase)
        relative_expressions = (
            nonlinear_relative_compiler.relative_state_expressions(
                phase,
                third_body_tables,
                build.layout,
            )
            if nonlinear_model is not None
            and nonlinear_model.propagation_mode is RelativePropagationMode.COUPLED_ECI
            else None
        )
        constraint_context = constraint_compiler.ConstraintContext(
            vector_functions=vf,
            layout=build.layout,
            declared_phase=phase,
            phase_index=build.resolved.index,
            mu_m3ps2=context.mu_m3ps2,
            cr3bp_system=phase_models.cr3bp_model(phase),
            cr3bp_dimensional=phase_models.cr3bp_is_dimensional(phase),
            is_relative_phase=phase_models.is_relative_phase(phase),
            relative_expressions=relative_expressions,
            third_body_tables=third_body_tables,
            solar_direction_table=asset_solar_direction_tables.get(build.resolved.index),
            solar_position_table=asset_solar_position_tables.get(build.resolved.index),
        )

        constraint_compiler.apply_constraints(
            build.asset_phase, phase.constraints, constraint_context
        )


def _apply_initial_conditions(build: CompiledPhase, built: Sequence[CompiledPhase]) -> None:
    """Fix time, chief, mass and attitude only at the start of the relevant chain."""
    phase = build.constraint_override or build.phase
    asset_phase = build.asset_phase
    nonlinear_model = phase_models.nonlinear_relative_model(phase)
    if build.resolved.index == 0:
        front = constraint_compiler.get_state_constraint(phase, "Front")
        groups = constraint_compiler.state_groups(front)
        # Coupled relative constraints use position and velocity expressions
        # only. Their time always needs its own boundary condition.
        coupled = (
            nonlinear_model is not None
            and nonlinear_model.propagation_mode is RelativePropagationMode.COUPLED_ECI
        )
        if coupled or ("t" not in groups and "time" not in groups):
            fix_front_time(asset_phase, 0.0)
    if nonlinear_model is not None and phase.previous is None:
        nonlinear_relative_compiler.fix_initial_chief(asset_phase, nonlinear_model)

    if build.layout.has_state_group("mass"):
        spacecraft = phase.spacecraft
        if isinstance(spacecraft, str) or spacecraft is None:
            raise ValueError(f"Mass-carrying phase {phase.name!r} requires a Spacecraft object.")
        has_mass_predecessor = any(
            previous_build.phase is phase.previous and previous_build.layout.has_state_group("mass")
            for previous_build in built
        )
        if not has_mass_predecessor:
            asset_phase.addBoundaryValue(
                "Front",
                ["M"],
                np.asarray([float(spacecraft.initial_mass_kg)], dtype=float),
            )
        dry_mass_kg = float(spacecraft.dry_mass_kg)
        if dry_mass_kg > 0.0:
            asset_phase.addLUVarBound("Back", "M", dry_mass_kg, float(spacecraft.initial_mass_kg))
    has_attitude_predecessor = any(
        previous_build.phase is phase.previous and previous_build.layout.has_state_group("attitude")
        for previous_build in built
    )
    phase_compiler.apply_control_constraints(
        asset_phase,
        phase,
        build.layout,
        fix_initial_attitude=not has_attitude_predecessor,
    )


def _apply_time_bounds(build: CompiledPhase) -> None:
    """Enforce both absolute end-time bounds and any explicit duration bounds."""
    asset_phase = build.asset_phase
    bounds = build.resolved.bounds_s or (0.0, 1.0)
    tmin, tmax = map(float, bounds)
    add_back_time_bound(asset_phase, build.layout.state_dim, tmin, tmax)
    declared_phase = build.phase
    if declared_phase.tof_is_relative and declared_phase.tof_bounds_s is not None:
        duration_min_s, duration_max_s = map(
            float,
            declared_phase.tof_bounds_s,
        )
        asset_phase.addLowerDeltaTimeBound(max(duration_min_s, build.resolved.minimum_duration_s))
        asset_phase.addUpperDeltaTimeBound(duration_max_s)
    else:
        asset_phase.addLowerDeltaTimeBound(build.resolved.minimum_duration_s)
