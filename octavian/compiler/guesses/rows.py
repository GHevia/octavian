"""Convert initial histories to the state, time and control columns of each phase."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ...astro.types import as_vec3
from ...control import ThrustControl
from ...coordinates import (
    CARTESIAN_MASS_THRUST,
    StateLayout,
)
from ...dynamics.formulations import nonlinear_relative_model
from ...dynamics.propulsion import (
    first_thruster,
    powered_phase_kind,
    thrust_control_for_phase,
)
from ...dynamics.selection import layout_for_phase
from ...phase import Phase
from ...relative import (
    NonlinearRelative,
    RelativePropagationMode,
    relative_state_to_classical_relative_orbital_elements,
    relative_state_to_relative_orbital_elements,
)
from ...relative.solar import circular_chief_state
from ...relative.transforms import relative_to_inertial_state, ric_basis
from ...specs import BoundaryState
from ..resolution import ResolvedPhase


def augment_powered_guess(
    base_guess: Sequence[np.ndarray],
    *,
    phase: Phase,
    mass0_kg: float,
    thrust_N: float,
    isp_s: float,
) -> list[np.ndarray]:
    """Add mass and the selected thrust/attitude representation to a guess."""
    rows = [np.asarray(row, dtype=float).reshape(-1) for row in base_guess]
    if not rows:
        return []

    delta_velocity = as_vec3(rows[-1][3:6] - rows[0][3:6])
    delta_velocity_magnitude = float(np.linalg.norm(delta_velocity))
    direction = (
        delta_velocity / delta_velocity_magnitude
        if delta_velocity_magnitude > 0.0
        else np.zeros(3, dtype=float)
    )

    duration_s = max(float(rows[-1][6] - rows[0][6]), 1.0)
    mass_flow_kgps = float(thrust_N) / (float(isp_s) * 9.80665)
    acceleration_mps2 = float(thrust_N) / max(float(mass0_kg), 1.0)
    impulsive_burn_time_s = delta_velocity_magnitude / max(acceleration_mps2, 1e-12)
    throttle = min(1.0, max(0.0, impulsive_burn_time_s / duration_s))
    control = throttle * direction

    augmented: list[np.ndarray] = []
    mass_start_kg = float(phase.info.get("_mass_guess_start_kg", mass0_kg))
    control_config = thrust_control_for_phase(phase)
    attitude = _attitude_guess_start(phase, control_config)
    for index, row in enumerate(rows):
        fraction = index / max(len(rows) - 1, 1)
        mass = max(
            mass_start_kg - mass_flow_kgps * throttle * duration_s * fraction,
            1.0,
        )
        if control_config.representation == "vector":
            vector_control = control
            if control_config.frame == "ric":
                vector_control = throttle * (ric_basis(row[0:3], row[3:6]) @ direction)
            controls = vector_control
            states = np.hstack([row[0:6], mass])
        elif control_config.representation == "fixed":
            controls = np.asarray([throttle], dtype=float)
            states = np.hstack([row[0:6], mass])
        else:
            controls = np.asarray([throttle, 0.0, 0.0, 0.0], dtype=float)
            states = np.hstack([row[0:6], mass, attitude])
        augmented.append(np.hstack([states, row[6], controls]))
    return augmented


def augment_mass_coast_guess(
    base_guess: Sequence[np.ndarray],
    *,
    phase: Phase,
    mass0_kg: float,
) -> list[np.ndarray]:
    """Add constant mass and optional kinematic-attitude states."""
    mass_start_kg = float(phase.info.get("_mass_guess_start_kg", mass0_kg))
    control_config = thrust_control_for_phase(phase)
    attitude = _attitude_guess_start(phase, control_config)
    augmented: list[np.ndarray] = []
    for row in base_guess:
        rvt = np.asarray(row, dtype=float).reshape(-1)
        if control_config.carries_attitude:
            augmented.append(
                np.hstack(
                    [
                        rvt[0:6],
                        mass_start_kg,
                        attitude,
                        rvt[6],
                        np.zeros(3, dtype=float),
                    ]
                )
            )
        else:
            augmented.append(np.hstack([rvt[0:6], mass_start_kg, rvt[6]]))
    return augmented


def augment_powered_relative_guess(
    coupled_guess: Sequence[np.ndarray],
    *,
    relative_guess: Sequence[np.ndarray],
    phase: Phase,
    mass0_kg: float,
    thrust_N: float,
    isp_s: float,
) -> list[np.ndarray]:
    """Add deputy mass and configured thrust controls to relative rows.

    Input rows use ``[chief r,v, deputy r,v, t]``. Output rows use
    ``[chief r,v, deputy r,v, mass, t, control]``. The deterministic control
    seed follows the endpoint RIC-velocity change, rotated into ECI at each
    sample when inertial vector controls are selected. It is only an initial
    optimizer guess; the solved control follows the configured representation.
    """
    rows = [np.asarray(row, dtype=float).reshape(-1) for row in coupled_guess]
    if not rows:
        return []
    if any(row.size != 13 for row in rows):
        raise ValueError("Coupled relative guess rows must contain 12 states and time")
    relative_rows = [np.asarray(row, dtype=float).reshape(-1) for row in relative_guess]
    if len(relative_rows) != len(rows) or any(row.size != 7 for row in relative_rows):
        raise ValueError("Relative control seeding requires matching RIC state/time rows")

    delta_velocity = as_vec3(relative_rows[-1][3:6] - relative_rows[0][3:6])
    delta_velocity_magnitude = float(np.linalg.norm(delta_velocity))
    has_direction = delta_velocity_magnitude > 1.0e-12
    direction = (
        delta_velocity / delta_velocity_magnitude
        if has_direction
        else np.asarray([1.0, 0.0, 0.0], dtype=float)
    )
    duration_s = max(float(rows[-1][12] - rows[0][12]), 1.0)
    mass_flow_kgps = float(thrust_N) / (float(isp_s) * 9.80665)
    acceleration_mps2 = float(thrust_N) / max(float(mass0_kg), 1.0)
    impulsive_burn_time_s = delta_velocity_magnitude / max(acceleration_mps2, 1.0e-12)
    throttle = min(1.0, max(0.0, impulsive_burn_time_s / duration_s)) if has_direction else 1.0e-3
    mass_start_kg = float(phase.info.get("_mass_guess_start_kg", mass0_kg))
    control_config = thrust_control_for_phase(phase)
    attitude = _attitude_guess_start(phase, control_config)
    augmented: list[np.ndarray] = []
    for index, row in enumerate(rows):
        fraction = index / max(len(rows) - 1, 1)
        mass = max(
            mass_start_kg - mass_flow_kgps * throttle * duration_s * fraction,
            1.0,
        )
        if control_config.representation == "vector":
            control = throttle * direction
            if control_config.frame == "inertial":
                control = throttle * (ric_basis(row[0:3], row[3:6]).T @ direction)
            states = np.hstack([row[0:12], mass])
            controls = control
        elif control_config.representation == "fixed":
            states = np.hstack([row[0:12], mass])
            controls = np.asarray([throttle], dtype=float)
        else:
            states = np.hstack([row[0:12], mass, attitude])
            controls = np.asarray([throttle, 0.0, 0.0, 0.0], dtype=float)
        augmented.append(np.hstack([states, row[12], controls]))
    return augmented


def augment_relative_mass_coast_guess(
    coupled_guess: Sequence[np.ndarray],
    *,
    phase: Phase,
    mass0_kg: float,
) -> list[np.ndarray]:
    """Add constant deputy mass and optional attitude to relative coast rows."""
    mass_start_kg = float(phase.info.get("_mass_guess_start_kg", mass0_kg))
    control_config = thrust_control_for_phase(phase)
    attitude = _attitude_guess_start(phase, control_config)
    augmented: list[np.ndarray] = []
    for raw_row in coupled_guess:
        row = np.asarray(raw_row, dtype=float).reshape(-1)
        if row.size != 13:
            raise ValueError("Coupled relative guess rows must contain 12 states and time")
        if control_config.carries_attitude:
            augmented.append(
                np.hstack(
                    [
                        row[0:12],
                        mass_start_kg,
                        attitude,
                        row[12],
                        np.zeros(3, dtype=float),
                    ]
                )
            )
        else:
            augmented.append(np.hstack([row[0:12], mass_start_kg, row[12]]))
    return augmented


def _attitude_guess_start(
    phase: Phase,
    control: ThrustControl,
) -> np.ndarray:
    """Return the inherited or configured Euler-angle seed."""
    value = phase.info.get(
        "_attitude_guess_start_rad",
        control.initial_angles_rad,
    )
    return np.asarray(value, dtype=float).reshape(3)


def prepare_phase_guess(
    phase: Phase,
    guess: Sequence[np.ndarray],
    *,
    carries_mass: bool = False,
    resolved: ResolvedPhase | None = None,
) -> tuple[list[np.ndarray], StateLayout, str | None]:
    """Shape public guess rows for the selected dynamics implementation."""
    if resolved is None:
        layout = layout_for_phase(phase, carries_mass=carries_mass)
        propulsion_kind = powered_phase_kind(phase)
    else:
        layout = resolved.layout
        propulsion_kind = resolved.powered_kind
        carries_mass = resolved.dynamics.carries_mass
    nonlinear_model = nonlinear_relative_model(phase)
    if nonlinear_model is not None:
        rows = [np.asarray(row, dtype=float).reshape(-1) for row in guess]
        compiled_width = layout.state_dim + 1 + layout.control_dim
        if rows and all(row.size == compiled_width for row in rows):
            return rows, layout, propulsion_kind
        coupled_rows = augment_nonlinear_relative_guess(rows, nonlinear_model)
        if propulsion_kind is None and not carries_mass:
            return coupled_rows, layout, None

        spacecraft = phase.spacecraft
        if isinstance(spacecraft, str) or spacecraft is None:
            raise ValueError(f"Mass-carrying phase {phase.name!r} requires a Spacecraft object.")
        if propulsion_kind is None:
            return (
                augment_relative_mass_coast_guess(
                    coupled_rows,
                    phase=phase,
                    mass0_kg=float(spacecraft.initial_mass_kg),
                ),
                layout,
                None,
            )
        thruster = first_thruster(phase)
        return (
            augment_powered_relative_guess(
                coupled_rows,
                relative_guess=rows,
                phase=phase,
                mass0_kg=float(spacecraft.initial_mass_kg),
                thrust_N=float(thruster.thrust_N),
                isp_s=float(thruster.isp_s),
            ),
            layout,
            propulsion_kind,
        )
    if propulsion_kind is None and not carries_mass:
        return [np.asarray(row, dtype=float) for row in guess], layout, None

    rows = [np.asarray(row, dtype=float).reshape(-1) for row in guess]
    compiled_width = layout.state_dim + 1 + layout.control_dim
    if rows and all(row.size == compiled_width for row in rows):
        return rows, layout, propulsion_kind
    if (
        propulsion_kind is not None
        and rows
        and layout is not CARTESIAN_MASS_THRUST
        and all(
            row.size == CARTESIAN_MASS_THRUST.state_dim + 1 + CARTESIAN_MASS_THRUST.control_dim
            for row in rows
        )
    ):
        # Specialized low-thrust seeds use the legacy [R,V,M,t,U] layout.
        # Project them back to public [R,V,t] before adding the selected
        # fixed-direction or Euler representation.
        rows = [
            np.hstack(
                [
                    row[0:6],
                    row[CARTESIAN_MASS_THRUST.time_column],
                ]
            )
            for row in rows
        ]
        guess = rows

    spacecraft = phase.spacecraft
    if isinstance(spacecraft, str) or spacecraft is None:
        raise ValueError(f"Mass-carrying phase {phase.name!r} requires a Spacecraft object.")
    if propulsion_kind is None:
        return (
            augment_mass_coast_guess(
                guess,
                phase=phase,
                mass0_kg=float(spacecraft.initial_mass_kg),
            ),
            layout,
            None,
        )

    thruster = first_thruster(phase)
    if float(thruster.thrust_N) <= 0.0 or float(thruster.isp_s) <= 0.0:
        raise ValueError(f"Powered phase {phase.name!r} requires thrust_N > 0 and isp_s > 0.")
    return (
        augment_powered_guess(
            guess,
            phase=phase,
            mass0_kg=float(spacecraft.initial_mass_kg),
            thrust_N=float(thruster.thrust_N),
            isp_s=float(thruster.isp_s),
        ),
        layout,
        propulsion_kind,
    )


def augment_nonlinear_relative_guess(
    relative_guess: Sequence[np.ndarray],
    model: NonlinearRelative,
) -> list[np.ndarray]:
    """Convert public RIC seed rows into the selected native formulation.

    CWH supplies a fast, smooth initial guess only.  The compiled ODE and all
    constraints remain full nonlinear dynamics.
    """
    augmented: list[np.ndarray] = []
    for raw_row in relative_guess:
        row = np.asarray(raw_row, dtype=float).reshape(-1)
        if row.size != 7:
            raise ValueError(
                "A nonlinear relative initial guess must contain "
                "[R, I, C, Rdot, Idot, Cdot, t] rows"
            )
        mode = model.propagation_mode
        if mode is RelativePropagationMode.NONLINEAR_RIC:
            augmented.append(row.copy())
            continue
        chief = circular_chief_state(
            model.chief_initial_state_eci,
            float(row[6]),
            model.mean_motion_radps,
        )
        relative = BoundaryState(row[0:3], row[3:6])
        if mode is RelativePropagationMode.COUPLED_RIC:
            augmented.append(
                np.hstack(
                    [
                        chief.r_m,
                        chief.v_mps,
                        relative.r_m,
                        relative.v_mps,
                        float(row[6]),
                    ]
                )
            )
            continue
        if mode is RelativePropagationMode.DAMICO:
            elements = relative_state_to_relative_orbital_elements(
                chief,
                relative,
                mu_m3ps2=model.central_body.mu_m3ps2,
            )
            augmented.append(np.hstack([elements.as_vector(), float(row[6])]))
            continue
        if mode is RelativePropagationMode.CLASSICAL_ELEMENTS:
            elements = relative_state_to_classical_relative_orbital_elements(
                chief,
                relative,
                mu_m3ps2=model.central_body.mu_m3ps2,
            )
            augmented.append(np.hstack([elements.as_vector(), float(row[6])]))
            continue
        deputy = relative_to_inertial_state(chief, relative)
        augmented.append(
            np.hstack(
                [
                    chief.r_m,
                    chief.v_mps,
                    deputy.r_m,
                    deputy.v_mps,
                    float(row[6]),
                ]
            )
        )
    return augmented
