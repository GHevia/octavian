"""Earth-centered example 11f: minimum-time LEO to GEO spiral with illustrative propulsion.

Run: python examples/composable/earth_centered/11f_leo_to_geo.py
"""

from __future__ import annotations

import numpy as np

from octavian import (
    Dynamics,
    Mission,
    Phase,
    Spacecraft,
    Thruster,
    constraints,
    guesses,
    objectives,
    state,
)
from octavian.solvers import SolverOptions
from octavian.viz.plotly import save_trajectory_html

MU = 3.986004418e14
INITIAL_RADIUS_M = 7_000_000.0
TARGET_RADIUS_M = 42_164_000.0


spacecraft = Spacecraft(
    name="Electric orbit-raising vehicle",
    dry_mass_kg=20.0,
    thrusters=[
        Thruster(
            name="main",
            thrust_N=1.8,
            isp_s=1_800.0,
            propellant_mass_kg=8.0,
        )
    ],
)

initial_state = state(
    [INITIAL_RADIUS_M, 0.0, 0.0],
    [0.0, float(np.sqrt(MU / INITIAL_RADIUS_M)), 0.0],
)
terminal_seed_anchor = state(
    [TARGET_RADIUS_M, 0.0, 0.0],
    [0.0, float(np.sqrt(MU / TARGET_RADIUS_M)), 0.0],
)

orbit_raise = Phase(
    name="electric_orbit_raise",
    mode="low_thrust",
    spacecraft=spacecraft,
    dynamics=Dynamics(mu_m3ps2=MU),
    initial_state=initial_state,
    # This Cartesian state chooses scaling and the spiral target radius. The
    # terminal constraints below leave orbital phase free.
    final_state=terminal_seed_anchor,
    tof_bounds_s=(15.0 * 3_600.0, 24.0 * 3_600.0),
    initial_guess=guesses.low_thrust_spiral(
        throttle=0.87,
        steps_per_orbit=360,
    ),
    constraints=[
        constraints.state(initial_state, where="Front"),
        constraints.min_radius(6_900_000.0),
        constraints.semi_major_axis(TARGET_RADIUS_M, where="Back"),
        constraints.eccentricity(0.0, where="Back"),
    ],
)

mission = Mission(
    name="LEO to GEO – minimum time",
    phases=[orbit_raise],
    objectives=[objectives.minimize_total_time(weight=0.01)],
    mesh_nsegs_transfer=250,
    solver_options=SolverOptions(
        print_level=0,
        max_ls_iters=5,
        max_iterations=180,
        transcription_mode="LGL7",
        enable_adaptive_mesh=False,
        asset_threads=(1, 1),
    ),
)


# Reuse the full state, mass and control history after a feasibility recovery.
for _attempt in range(2):
    solution = mission.solve()
    if not solution.ok:
        raise RuntimeError(solution.summary())
    if solution.optimality_converged:
        break
    orbit_raise.initial_guess = solution.trajectory_guess()

# Refine the transcription and only publish an optimizer-converged result.
mission.mesh_nsegs_transfer = 500
mission.solver_options.feasibility_tolerance = 1e-9
orbit_raise.initial_guess = solution.trajectory_guess()
solution = mission.solve()
print(solution.summary())
if not solution.ok or not solution.optimality_converged:
    raise RuntimeError("LEO to GEO optimization did not converge.")
if not all(row["satisfied"] for row in solution.result.info["constraint_report"]):
    raise RuntimeError("Terminal constraints failed.")

save_trajectory_html(
    solution.traj,
    "traj_leo_to_geo.html",
    phase_segments=solution.result.info["phase_segments"],
    title=mission.name,
    use_earth_texture=False,
)
