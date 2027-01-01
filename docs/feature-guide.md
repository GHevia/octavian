# Feature Guide

This page is the shortest route from a mission-design need to an executable
example. Public features should appear here when they are intended for normal
user scripts.

| Need | Primary API | Tutorial or guide | Executable example |
| --- | --- | --- | --- |
| Standard free-time transfer | [`two_burn_rendezvous(...)`](api.md#octavian.quick.two_burn_rendezvous) | [Getting Started](tutorials/getting-started.md) | [01 two impulse free time](https://github.com/GHevia/octavian/blob/dev/examples/quick/01_two_impulse_free_time.py) |
| Relative coast–burn–coast hop | [`relative_hop(...)`](api.md#octavian.quick.relative_hop) | [Mission Patterns](tutorials/mission-patterns.md) | [06 relative hop](https://github.com/GHevia/octavian/blob/dev/examples/quick/06_relative_hop.py) |
| Multiple relative transfers | [`relative_transfer_chain(...)`](api.md#octavian.quick.relative_transfer_chain) | [Mission Patterns](tutorials/mission-patterns.md) | [07 relative transfer chain](https://github.com/GHevia/octavian/blob/dev/examples/quick/07_relative_transfer_chain.py) |
| Arbitrary linked phases | [`Mission`](api.md#octavian.mission.Mission), [`Phase`](api.md#octavian.phase.Phase), [`Link`](api.md#octavian.links.Link) | [Concepts](concepts.md) | [02 precoast continuous link](https://github.com/GHevia/octavian/blob/dev/examples/composable/earth_centered/02_precoast_continuous_link.py) |
| Finite burns and mass continuity | `mode="finite_thrust"` | [Mission Patterns](tutorials/mission-patterns.md) | [24 relative finite burn coast](https://github.com/GHevia/octavian/blob/dev/examples/composable/relative/24_relative_finite_burn_coast.py) |
| RIC/fixed/Euler thrust direction | [`ThrustControl`](api.md#octavian.control.ThrustControl) | [Thrust Direction And Attitude](tutorials/thrust-control.md) | [12 thrust frames and attitude](https://github.com/GHevia/octavian/blob/dev/examples/composable/earth_centered/12_thrust_frames_and_attitude.py) |
| CWH and exact relative motion | [`Dynamics.cwh`](api.md#octavian.models.Dynamics.cwh), [`Dynamics.relative`](api.md#octavian.models.Dynamics.relative) | [Concepts](concepts.md) | [21 exact ric formulations](https://github.com/GHevia/octavian/blob/dev/examples/composable/relative/21_exact_ric_formulations.py) |
| D'Amico/classical ROE targeting | relative-element constraints | [Mission Patterns](tutorials/mission-patterns.md) | [22 damico free time target](https://github.com/GHevia/octavian/blob/dev/examples/composable/relative/22_damico_free_time_target.py) |
| Three-burn relative topology | composable relative phases | [Mission Patterns](tutorials/mission-patterns.md) | [25 relative three burn transfer](https://github.com/GHevia/octavian/blob/dev/examples/composable/relative/25_relative_three_burn_transfer.py) |
| Coordinate and representation conversion | `octavian.relative` transforms | [Concepts](concepts.md) | [18 relative representations](https://github.com/GHevia/octavian/blob/dev/examples/composable/relative/18_relative_representations.py) |
| Analysis-only propagation | [`octavian.propagate`](api.md#octavian.propagate) | [Analysis Propagation](tutorials/propagation.md) | [08 propagation models](https://github.com/GHevia/octavian/blob/dev/examples/quick/08_propagation_models.py) |
| Mean J2 propagation and osculating states | [`MeanElements.from_classical`](api.md#octavian.astro.mean_elements.MeanElements.from_classical), [`propagate.mean_elements`](api.md#octavian.propagate.mean_elements) | [Mean elements](tutorials/propagation.md#mean-elements-and-short-period-reconstruction) | [11e mean element propagation](https://github.com/GHevia/octavian/blob/dev/examples/composable/earth_centered/11e_mean_element_propagation.py) |
| J2 and Sun/Moon gravity | [`Perturbations`](api.md#octavian.models.Perturbations) | [Mission Patterns](tutorials/mission-patterns.md) | [10 sun moon perturbations](https://github.com/GHevia/octavian/blob/dev/examples/composable/earth_centered/10_sun_moon_perturbations.py) |
| Cannonball drag and SRP | [`Cannonball`](api.md#octavian.forces.Cannonball), [`Perturbations`](api.md#octavian.models.Perturbations) | [Cannonball Drag And SRP](tutorials/cannonball-forces.md) | [27 cannonball drag srp](https://github.com/GHevia/octavian/blob/dev/examples/composable/relative/27_cannonball_drag_srp.py) |
| Solar-phase constraints | [`constraints.solar_phase_angle`](api.md#octavian.constraints.solar_phase_angle) | [Mission Patterns](tutorials/mission-patterns.md) | [20 perturbed relative solar](https://github.com/GHevia/octavian/blob/dev/examples/composable/relative/20_perturbed_relative_solar.py) |
| RIC trajectory and time histories | [`solution.viz()`](api.md#octavian.results.solution.Solution.viz) | [Concepts](concepts.md) | [19 nonlinear relative rendezvous](https://github.com/GHevia/octavian/blob/dev/examples/composable/relative/19_nonlinear_relative_rendezvous.py) |
| 2D/3D PNG/JPEG plots or GUI windows | [`save_trajectory_image`](api.md#octavian.viz.matplotlib.save_trajectory_image), [`octavian.viz.matplotlib`](api.md#octavian.viz.matplotlib) | [Output And Visualization](tutorials/output-files.md) | [02 matplotlib plots](https://github.com/GHevia/octavian/blob/dev/examples/outputs/02_matplotlib_plots.py) |
| Earth–Moon/general CR3BP | [`CR3BPSystem`](api.md#octavian.cislunar.model.CR3BPSystem), [`Dynamics.cr3bp`](api.md#octavian.models.Dynamics.cr3bp) | [Cislunar CR3BP](tutorials/cislunar-cr3bp.md) | [29 earth moon cr3bp](https://github.com/GHevia/octavian/blob/dev/examples/composable/cislunar/29_earth_moon_cr3bp.py) |
| Periodic orbits at a Jacobi value | [`constraints.periodic_state`](api.md#octavian.constraints.periodic_state), [`constraints.jacobi_constant`](api.md#octavian.constraints.jacobi_constant) | [Cislunar Design Guide](examples/cislunar.md) | [33 jacobi targeted periodic orbit](https://github.com/GHevia/octavian/blob/dev/examples/composable/cislunar/33_jacobi_targeted_periodic_orbit.py) |
| Periodic-orbit family continuation | [`guesses.trajectory`](api.md#octavian.guesses.trajectory), Jacobi targeting | [Cislunar Design Guide](examples/cislunar.md) | [34 jacobi targeted periodic orbit family](https://github.com/GHevia/octavian/blob/dev/examples/composable/cislunar/34_jacobi_targeted_periodic_orbit_family.py) |
| STK/OEM/BSP/CSV output | [`solution.export_ephemeris`](api.md#octavian.results.solution.Solution.export_ephemeris) | [Output And Visualization](tutorials/output-files.md) | [01 ephemeris files](https://github.com/GHevia/octavian/blob/dev/examples/outputs/01_ephemeris_files.py) |
| JSON/YAML missions | [`load_mission(...)`](api.md#octavian.config.load_mission) | [JSON And YAML Missions](tutorials/config-files.md) | [01 two impulse transfer](https://github.com/GHevia/octavian/blob/dev/examples/config/01_two_impulse_transfer.json) |

Lower-level helpers and complete signatures are listed in the [API Reference](api.md).
The examples stay intentionally direct: copy one, change the declarations, and
run it as a normal Python script.

## Spherical-harmonic gravity

Use `Perturbations(spherical_harmonics=SphericalHarmonics(...))` for fully normalized
zonal, tesseral, and sectoral gravity with explicit degree/order and body rotation.
The Python ASSET-expression backend and optional compiled C++ backend share the
same mission API. See [Spherical-Harmonic Gravity](tutorials/spherical-harmonics.md)
for coefficient conventions, example configuration, and native build instructions.
