"""Example 11d: exact circular/equatorial targeting and explicit alternatives.

Run: python examples/composable/earth_centered/11d_circular_equatorial_target.py
"""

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

MU = 3.986004418e14
INITIAL_EPOCH = "2026-01-01T00:00:00Z"
INITIAL_RADIUS_M = 7_000_000.0
TARGET_RADIUS_M = 7_200_000.0
TARGET_INCLINATION_DEG = 0.0

spacecraft = Spacecraft(
    name="100 mN electric vehicle",
    dry_mass_kg=20.0,
    thrusters=[Thruster(thrust_N=0.1, isp_s=1800.0, propellant_mass_kg=3.0)],
)
initial_tilt = np.deg2rad(1.0)
initial_speed = np.sqrt(MU / INITIAL_RADIUS_M)
initial = state(
    [INITIAL_RADIUS_M, 0, 0],
    [0, initial_speed * np.cos(initial_tilt), initial_speed * np.sin(initial_tilt)],
)
inclination = np.deg2rad(TARGET_INCLINATION_DEG)
speed = np.sqrt(MU / TARGET_RADIUS_M)
target = state(
    [TARGET_RADIUS_M, 0, 0], [0, speed * np.cos(inclination), speed * np.sin(inclination)]
)

dynamics = Dynamics(mu_m3ps2=MU)
tof_bounds_s = (24 * 3600.0, 24.2 * 3600.0)
solver_options = SolverOptions(
    print_level=0,
    max_ls_iters=5,
    transcription_mode="LGL5",
    enable_adaptive_mesh=False,
    asset_threads=(1, 1),
)

# Target a circular, prograde equatorial orbit using orbital elements.
transfer = Phase(
    name="electric_raise_and_plane_change",
    mode="low_thrust",
    spacecraft=spacecraft,
    dynamics=dynamics,
    initial_state=initial,
    final_state=target,
    tof_bounds_s=tof_bounds_s,
    initial_guess=guesses.low_thrust_qlaw(throttle=0.85, plane_tol_deg=0.05),
    constraints=[
        constraints.state(initial, where="Front"),
        constraints.min_radius(6_900_000),
        constraints.semi_major_axis(TARGET_RADIUS_M, where="Back"),
        constraints.eccentricity(0.0, where="Back"),
        constraints.inclination_deg(TARGET_INCLINATION_DEG, where="Back"),
    ],
)
mission = Mission(
    name="Circular equatorial low-thrust targeting",
    initial_epoch=INITIAL_EPOCH,
    phases=[transfer],
    objectives=[objectives.minimize_propellant()],
    mesh_nsegs_transfer=120,
    solver_options=solver_options,
)
solution = mission.solve()
if not solution.ok:
    raise RuntimeError("Automatic circular/equatorial targeting failed.")
print(solution.summary())

# Solve the same transfer with explicit arrival constraints. Zero flight-path
# angle and circular speed give a circular orbit. z = vz = 0 sets the plane.
# The inclination target above also selects prograde motion.
explicit_transfer = Phase(
    name="electric_raise_and_plane_change",
    mode="low_thrust",
    spacecraft=spacecraft,
    dynamics=dynamics,
    initial_state=initial,
    final_state=target,
    tof_bounds_s=tof_bounds_s,
    initial_guess=solution.trajectory_guess(),
    constraints=[
        constraints.state(initial, where="Front"),
        constraints.min_radius(6_900_000),
        constraints.semi_major_axis(TARGET_RADIUS_M, where="Back"),
        constraints.flight_path_angle_deg(0.0, where="Back"),
        constraints.velocity_magnitude(speed, where="Back"),
        constraints.state_component("z", 0.0, where="Back"),
        constraints.state_component("vz", 0.0, where="Back"),
    ],
)
explicit_mission = Mission(
    name="Explicit circular equatorial targeting",
    initial_epoch=INITIAL_EPOCH,
    phases=[explicit_transfer],
    objectives=[objectives.minimize_propellant()],
    mesh_nsegs_transfer=120,
    solver_options=solver_options,
)
solution = explicit_mission.solve()
if not solution.ok:
    raise RuntimeError("Explicit circular/equatorial targeting failed.")
print(solution.summary())
solution.viz().save_html("traj_circular_equatorial_target.html", color_by="throttle")
solution.viz().save_propulsion_html("propulsion_circular_equatorial_target.html")
