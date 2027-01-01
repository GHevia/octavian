"""Turn solved ASSET phases into trajectories, maneuver records and diagnostics."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..compiler import nonlinear_relative
from ..compiler.linking import predecessor
from ..compiler.mission import CompiledMission
from ..compiler.phase import CompiledPhase, trajectory_rvt
from ..compiler.resolution import ResolvedMission
from ..constraints import ConstraintReportContext
from ..dynamics import DynamicsModel, formulations, propulsion
from ..relative import RelativePropagationMode
from ..solvers.asset import AssetSolveReport
from ..types import Maneuver
from .result import RendezvousResult


@dataclass(slots=True)
class PhaseHistory:
    """Native solver rows and public position, velocity and time for one phase."""

    build: CompiledPhase
    raw: np.ndarray
    trajectory: np.ndarray
    chief: np.ndarray | None = None
    deputy: np.ndarray | None = None
    solar_directions: np.ndarray | None = None


def extract_result(compiled: CompiledMission, report: AssetSolveReport) -> RendezvousResult:
    """Collect solved rows once. Keep feasibility and optimality distinct."""
    built = compiled.phases
    context = compiled.resolved
    guess_info = compiled.guess_info
    histories = [_read_history(build, context) for build in built]
    trajectory = _stitch_phase_trajectories([history.trajectory for history in histories])
    if trajectory is None:
        raise RuntimeError("Public phase trajectories have incompatible columns")
    constraints = _constraint_report(histories, context)
    violations = [row for row in constraints if not row.get("satisfied", False)]
    diagnostics = []
    if report.feasible:
        if not report.optimality_converged:
            diagnostics.append("ASSET returned a feasible trajectory, but optimality did not converge.")
        for row in violations:
            message = (
                "Post-solve constraint check outside tolerance for "
                f"{row.get('phase', '?')} {row.get('where', '?')} {row.get('constraint', '?')} "
                f"(target={row.get('target')}, actual={row.get('actual')}, error={row.get('error')})."
            )
            diagnostics.append(message)
    info = {
        "backend": "asset_composable",
        "transcription_mode": compiled.transcription_mode,
        "optimizer_converged": report.optimality_converged,
        "solve_report": report.to_dict(),
        "optimization_phases": list(report.optimization_phases),
        "reported_constraints_satisfied": not violations,
        "warnings": diagnostics,
        "constraint_report": constraints,
        "nphases": len(built),
        "r_unit_m": context.scaling.length_m,
        "v_unit_mps": context.scaling.velocity_mps,
        "t_unit_s": context.scaling.time_s,
        "scaling": context.scaling.to_dict(),
        "phase_solver_trajectories": [history.raw.tolist() for history in histories],
        "phase_time_columns": [build.layout.time_column for build in built],
        "state_layouts": [build.layout.name for build in built],
        "phase_guess_info": guess_info,
    }
    info.update(_model_info(context))
    info.update(_relative_histories(histories, context, trajectory))
    info.update(_control_histories(histories))
    info.update(_phase_summaries(histories))
    # Keep the original single-phase seed keys for callers of the older API.
    info.update(guess_info.get(0, {}))
    result = RendezvousResult(
        converged=report.feasible,
        asset_phases=tuple(build.asset_phase for build in built),
        asset_odes=tuple(build.ode for build in built),
        traj=trajectory,
        maneuvers=_maneuvers(histories),
        last_obj=float(getattr(compiled.problem.optimizer, "LastObjVal", np.nan)),
        info=info,
    )

    if "seed_precoast_s" in info:
        info["t1_sol_s"] = info["phase_segments"][0]["t_end_s"]
    if "seed_total_dv_mps" in info:
        info["tf_sol_s"] = result.tf_s()
    for message in diagnostics:
        warnings.warn(message, RuntimeWarning, stacklevel=2)
    return result


def _read_history(build: CompiledPhase, context: ResolvedMission) -> PhaseHistory:
    raw = np.asarray(build.asset_phase.returnTraj(), dtype=float)
    model = formulations.nonlinear_relative_model(build.phase)
    if model is None:
        return PhaseHistory(build, raw, trajectory_rvt(raw, build.layout))
    trajectory = nonlinear_relative.relative_trajectory_rvt(
        raw, build.phase, context.third_body_tables
    )
    chief, deputy = nonlinear_relative.absolute_trajectories(raw, build.phase)
    directions = None
    # The solar table spans the whole mission, including unconstrained phases.
    solar = next(iter(context.solar_direction_tables.values()), None)
    if solar is not None and model.propagation_mode is RelativePropagationMode.COUPLED_ECI:
        directions = nonlinear_relative.solar_directions_ric(raw, solar)
    return PhaseHistory(build, raw, trajectory, chief, deputy, directions)


def _model_info(context: ResolvedMission) -> dict[str, Any]:
    first = context.phases[0].phase
    dynamics = first.dynamics
    central_body = dynamics.central_body
    nonlinear = formulations.nonlinear_relative_model(first)
    model = "central_gravity"
    relative_mode = None
    system = None
    cr3bp_system = context.cr3bp_system
    if isinstance(dynamics.model, DynamicsModel):
        model = type(dynamics.model).__name__
    elif cr3bp_system is not None:
        model = "cr3bp"
        system = {
            "name": cr3bp_system.name,
            "primary": cr3bp_system.primary.name,
            "secondary": cr3bp_system.secondary.name,
            "separation_m": cr3bp_system.separation_m,
            "mass_parameter": cr3bp_system.mass_parameter,
            "mean_motion_radps": cr3bp_system.mean_motion_radps,
            "dimensional": context.cr3bp_dimensional,
        }
    elif nonlinear is not None:
        model = "nonlinear_relative"
        relative_mode = nonlinear.propagation_mode.value
    elif context.is_relative:
        model = "cwh"
        relative_mode = "cwh"
    return {
        "frame": dynamics.frame.to_dict(),
        "central_body": central_body.name if central_body is not None else dynamics.frame.origin,
        "mu_m3ps2": context.mu_m3ps2,
        "dynamics_model": model,
        "relative_reference_model": None,
        "cr3bp_system": system,
        "relative_propagation_mode": relative_mode,
    }


def _relative_histories(
    histories: list[PhaseHistory],
    context: ResolvedMission,
    trajectory: np.ndarray,
) -> dict[str, Any]:
    native = None
    phases = None
    if context.is_relative:
        phases = [h.raw[:, : h.build.layout.time_column + 1] for h in histories]
        native = _stitch_phase_trajectories(phases)

    chief = _stitch_phase_trajectories([h.chief for h in histories if h.chief is not None])
    deputy = _stitch_phase_trajectories([h.deputy for h in histories if h.deputy is not None])
    directions = _stitch_phase_trajectories(
        [h.solar_directions for h in histories if h.solar_directions is not None]
    )
    if directions is None and context.is_relative and context.solar_direction_tables:
        solar = next(iter(context.solar_direction_tables.values()))
        directions = solar.at(trajectory[:, 6])
    return {
        "native_relative_trajectory": native.tolist() if native is not None else None,
        "native_relative_phase_trajectories": [phase.tolist() for phase in phases]
        if phases
        else None,
        "chief_trajectory_eci": chief.tolist() if chief is not None else None,
        "deputy_trajectory_eci": deputy.tolist() if deputy is not None else None,
        "solar_directions_ric": directions.tolist() if directions is not None else None,
    }


def _control_histories(histories: list[PhaseHistory]) -> dict[str, Any]:
    """Convert native controls to physical units, keeping the phase order."""
    control_rows = []
    thrust_rows = []
    attitude_rows = []
    mass_rows = []
    declarations = []
    for history in histories:
        build, raw = history.build, history.raw
        layout = build.layout
        time = raw[:, layout.time_column]
        start = layout.time_column + 1
        controls = raw[:, start : layout.row_width].copy()
        control = propulsion.thrust_control_for_phase(build.phase)
        if (
            control.carries_attitude
            and layout.has_control_group("attitude_rate")
            and layout.has_state_group("attitude")
        ):
            rate_columns = list(layout.control_indices("attitude_rate"))
            controls[:, rate_columns] *= float(control.max_slew_rate_radps)
            angles = raw[:, list(layout.state_indices("attitude"))]
            attitude_rows.append(
                np.column_stack([angles, time, controls[:, rate_columns]]).tolist()
            )
        control_rows.append(np.column_stack([time, controls]).tolist())
        if layout.has_state_group("mass"):
            mass = raw[:, layout.state_indices("mass")[0]]
            mass_rows.append(np.column_stack([time, mass]).tolist())
        else:
            mass_rows.append([])

        throttle = np.zeros(len(time))
        thrust = 0.0
        if build.is_powered and (
            layout.has_control_group("thrust") or layout.has_control_group("throttle")
        ):
            declarations.append({"phase": build.phase.name, **control.to_dict()})
            if layout.has_control_group("thrust"):
                vector = controls[:, layout.control_indices("thrust")]
                throttle = np.linalg.norm(vector, axis=1)
            else:
                throttle = controls[:, layout.control_indices("throttle")[0]]
            thrust = float(propulsion.first_thruster(build.phase).thrust_N)
        thrust_rows.append(np.column_stack([time, throttle, thrust * throttle]).tolist())
    return {
        "phase_thrust_trajectories": thrust_rows,
        "phase_control_trajectories": control_rows,
        "phase_mass_trajectories": mass_rows,
        "attitude_phase_trajectories": attitude_rows,
        "thrust_controls": declarations,
    }


def _maneuvers(histories: list[PhaseHistory]) -> list[Maneuver]:
    """Measure each impulse at the same boundary used to compile its cost."""
    built = [history.build for history in histories]
    trajs = [history.trajectory for history in histories]
    maneuvers: list[Maneuver] = []
    if not built:
        return maneuvers
    departure = built[0].resolved.boundaries.front.reference_velocity_mps
    if departure is not None:
        first = trajs[0][0]
        maneuvers.append(
            Maneuver(
                r_m=first[:3], t_s=float(first[6]), dv_mps=first[3:6] - departure, name="Δv (start)"
            )
        )

    for i, current in enumerate(built):
        if not current.resolved.boundaries.front.is_link_impulse:
            continue
        previous = predecessor(current, built)
        if previous is None:
            continue
        incoming = trajs[previous.resolved.index][-1]
        outgoing = trajs[i][0]
        maneuvers.append(
            Maneuver(
                r_m=incoming[:3],
                t_s=float(incoming[6]),
                dv_mps=outgoing[3:6] - incoming[3:6],
                name=f"Δv ({current.phase.name} front/link)",
            )
        )

    arrival = built[-1].resolved.boundaries.back.reference_velocity_mps
    if arrival is not None:
        last = trajs[-1][-1]
        maneuvers.append(
            Maneuver(
                r_m=last[:3], t_s=float(last[6]), dv_mps=arrival - last[3:6], name="Δv (terminal)"
            )
        )
    return maneuvers


def _constraint_report(
    histories: list[PhaseHistory], context: ResolvedMission
) -> list[dict[str, Any]]:
    constraint_report = []
    for history in histories:
        build, phase_traj = history.build, history.trajectory
        constraint_phase = build.constraint_override or build.phase
        solar_direction_at = None
        if history.solar_directions is not None:
            solar_direction_at = _unit_vector_interpolator(
                phase_traj[:, 6], history.solar_directions
            )
        elif build.resolved.index in context.solar_direction_tables:
            solar_direction_at = context.solar_direction_tables[build.resolved.index].at
        report_context = ConstraintReportContext(
            phase_name=constraint_phase.name,
            phase_trajectory=phase_traj,
            native_trajectory=history.raw,
            relative_trajectory=phase_traj,
            layout=build.layout,
            mu_m3ps2=context.mu_m3ps2,
            cr3bp_system=formulations.cr3bp_model(constraint_phase),
            cr3bp_dimensional=formulations.cr3bp_is_dimensional(constraint_phase),
            solar_direction_at=solar_direction_at,
        )
        for constraint in constraint_phase.constraints:
            constraint_report.extend(constraint.report(report_context))

    return constraint_report


def _phase_summaries(histories: list[PhaseHistory]) -> dict[str, Any]:
    powered_phases: list[dict[str, float | str]] = []
    chemical_burns: list[dict[str, float | str]] = []
    phase_segments: list[dict[str, float | str]] = []

    for history in histories:
        build, phase_traj = history.build, history.trajectory
        mode = build.resolved.powered_kind
        if mode is None:
            mode = "relative_coast" if formulations.is_relative_phase(build.phase) else "coast"
        phase_segments.append(
            {
                "name": build.phase.name,
                "mode": mode,
                "t_start_s": float(phase_traj[0, 6]),
                "t_end_s": float(phase_traj[-1, 6]),
                "color": "red" if build.is_powered else "blue",
            }
        )
        if not build.is_powered:
            continue
        raw_traj = history.raw
        mass_index = build.layout.state_indices("mass")[0]
        mass_initial_kg = float(raw_traj[0, mass_index])
        mass_final_kg = float(raw_traj[-1, mass_index])
        propellant_used_kg = max(0.0, mass_initial_kg - mass_final_kg)
        equivalent_dv_mps = 0.0
        spacecraft = build.phase.spacecraft
        if not isinstance(spacecraft, str) and spacecraft is not None and mass_final_kg > 0.0:
            thruster = propulsion.first_thruster(build.phase)
            equivalent_dv_mps = (
                float(thruster.isp_s)
                * 9.80665
                * float(np.log(max(mass_initial_kg, mass_final_kg) / mass_final_kg))
            )
        summary = {
            "phase": build.phase.name,
            "kind": str(build.resolved.powered_kind),
            "t_start_s": float(phase_traj[0, 6]),
            "t_end_s": float(phase_traj[-1, 6]),
            "mass_initial_kg": mass_initial_kg,
            "mass_final_kg": mass_final_kg,
            "propellant_used_kg": propellant_used_kg,
            "equivalent_dv_mps": equivalent_dv_mps,
        }
        powered_phases.append(summary)
        if build.resolved.powered_kind == "chemical_burn":
            chemical_burns.append(dict(summary))

    return {
        "phase_segments": phase_segments,
        "powered_phases": powered_phases,
        "chemical_burns": chemical_burns,
    }


def _stitch_phase_trajectories(
    trajectories: Sequence[np.ndarray],
) -> np.ndarray | None:
    """Join compatible phase arrays while dropping duplicate link rows."""
    arrays = [np.asarray(trajectory, dtype=float) for trajectory in trajectories]
    if not arrays:
        return None
    if len({array.shape[1] for array in arrays}) != 1:
        return None
    pieces = [arrays[0]]
    for array in arrays[1:]:
        pieces.append(array[1:])
    return np.vstack(pieces)


def _unit_vector_interpolator(
    sample_times_s: np.ndarray,
    sample_vectors: np.ndarray,
):
    """Return a normalized component-wise interpolator for reporting."""
    times = np.asarray(sample_times_s, dtype=float)
    vectors = np.asarray(sample_vectors, dtype=float)

    def at(query_times_s):
        """Interpolate and renormalize vectors at requested times."""
        query = np.asarray(query_times_s, dtype=float)
        flat_query = query.reshape(-1)
        values = np.column_stack(
            [np.interp(flat_query, times, vectors[:, component]) for component in range(3)]
        )
        values /= np.linalg.norm(values, axis=1)[:, None]
        return values.reshape((*query.shape, 3))

    return at
