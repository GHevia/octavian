# Feature guide

What do you know about the flight? If you have a starting state and want
to predict the motion, use [propagation](tutorials/propagation.md). If you
know the destination and need to find the maneuvers, build a
[mission](concepts.md#mission).

For your first solve, follow [Getting Started](tutorials/getting-started.md).
If you already have a script open, [look up a Python name](api.md) or
choose a task below. Example links lead to executable scripts or a worked example with results.

## Plan a transfer

| Task and guide | Python API | Example |
| --- | --- | --- |
| [Standard free-time transfer](tutorials/getting-started.md) | [`two_burn_rendezvous(...)`](api.md#octavian.quick.two_burn_rendezvous) | [Free-time two-impulse transfer](https://github.com/GHevia/octavian/blob/dev/examples/quick/01_two_impulse_free_time.py) |
| [Arbitrary linked phases](tutorials/mission-patterns.md#pattern-4-explicit-phase-linking) | [`Mission`](api.md#octavian.mission.Mission), [`Phase`](api.md#octavian.phase.Phase), [`Link`](api.md#octavian.links.Link) | [Precoast continuous link](https://github.com/GHevia/octavian/blob/dev/examples/composable/earth_centered/02_precoast_continuous_link.py) |
| [Finite burns and mass continuity](tutorials/mission-patterns.md#pattern-14-compose-relative-finite-burns-and-coasts) | `mode="finite_thrust"` | [Finite burns and coasts](https://github.com/GHevia/octavian/blob/dev/examples/composable/relative/24_relative_finite_burn_coast.py) |
| [RIC/fixed/Euler thrust direction](tutorials/thrust-control.md) | [`ThrustControl`](api.md#octavian.control.ThrustControl) | [Thrust frames and attitude](https://github.com/GHevia/octavian/blob/dev/examples/composable/earth_centered/12_thrust_frames_and_attitude.py) |
| [JSON/YAML missions](tutorials/config-files.md) | [`load_mission(...)`](api.md#octavian.config.load_mission) | [Two-impulse transfer](https://github.com/GHevia/octavian/blob/dev/examples/config/01_two_impulse_transfer.json) |

## Choose a force model and propagate

| Task and guide | Python API | Example |
| --- | --- | --- |
| [Analysis-only propagation](tutorials/propagation.md) | [`octavian.propagate`](api.md#octavian.propagate) | [Propagation models](https://github.com/GHevia/octavian/blob/dev/examples/quick/08_propagation_models.py) |
| [Mean J2 propagation and osculating states](tutorials/propagation.md#mean-elements-and-short-period-reconstruction) | [`MeanElements.from_classical`](api.md#octavian.astro.mean_elements.MeanElements.from_classical), [`propagate.mean_elements`](api.md#octavian.propagate.mean_elements) | [Mean element propagation](https://github.com/GHevia/octavian/blob/dev/examples/composable/earth_centered/11e_mean_element_propagation.py) |
| [J2 and Sun/Moon gravity](tutorials/spherical-harmonics.md#propagation-optimization-and-third-bodies) | [`Perturbations`](api.md#octavian.models.Perturbations) | [Sun and Moon perturbations](https://github.com/GHevia/octavian/blob/dev/examples/composable/earth_centered/10_sun_moon_perturbations.py) |
| [Cannonball drag and SRP](tutorials/cannonball-forces.md) | [`Cannonball`](api.md#octavian.forces.Cannonball), [`Perturbations`](api.md#octavian.models.Perturbations) | [Cannonball drag SRP](https://github.com/GHevia/octavian/blob/dev/examples/composable/relative/27_cannonball_drag_srp.py) |
| [Compare gravity fields](#spherical-harmonic-gravity) | [`SphericalHarmonics.earth`](api.md#octavian.gravity.SphericalHarmonics.earth) | [Gravity beyond J2](examples/gravity.md) |

## Design relative motion

| Task and guide | Python API | Example |
| --- | --- | --- |
| [Relative coast–burn–coast hop](tutorials/mission-patterns.md) | [`relative_hop(...)`](api.md#octavian.quick.relative_hop) | [Relative hop](https://github.com/GHevia/octavian/blob/dev/examples/quick/06_relative_hop.py) |
| [Multiple relative transfers](tutorials/mission-patterns.md) | [`relative_transfer_chain(...)`](api.md#octavian.quick.relative_transfer_chain) | [Relative transfer chain](https://github.com/GHevia/octavian/blob/dev/examples/quick/07_relative_transfer_chain.py) |
| [CWH and exact relative motion](relative.md) | [`Dynamics.cwh`](api.md#octavian.models.Dynamics.cwh), [`Dynamics.relative`](api.md#octavian.models.Dynamics.relative) | [Exact RIC formulations](https://github.com/GHevia/octavian/blob/dev/examples/composable/relative/21_exact_ric_formulations.py) |
| [D’Amico and classical relative element targeting](tutorials/mission-patterns.md) | [`constraints.relative_orbital_element`](api.md#octavian.constraints.relative_orbital_element) | [D’Amico free time target](https://github.com/GHevia/octavian/blob/dev/examples/composable/relative/22_damico_free_time_target.py) |
| [Three-burn relative topology](examples/waypoint.md) | [`Phase`](api.md#octavian.phase.Phase) | [Relative three burn transfer](https://github.com/GHevia/octavian/blob/dev/examples/composable/relative/25_relative_three_burn_transfer.py) |
| [Coordinate and representation conversion](concepts.md#relative-motion) | [`relative.transforms`](api.md#octavian.relative.transforms) | [Relative representations](https://github.com/GHevia/octavian/blob/dev/examples/composable/relative/18_relative_representations.py) |
| [Solar-phase constraints](tutorials/mission-patterns.md#pattern-13-add-relative-safety-and-lighting-geometry) | [`constraints.solar_phase_angle`](api.md#octavian.constraints.solar_phase_angle) | [Perturbed relative solar](https://github.com/GHevia/octavian/blob/dev/examples/composable/relative/20_perturbed_relative_solar.py) |

## Work in the Earth–Moon system

| Task and guide | Python API | Example |
| --- | --- | --- |
| [Earth–Moon/general CR3BP](tutorials/cislunar-cr3bp.md) | [`CR3BPSystem`](api.md#octavian.cislunar.model.CR3BPSystem), [`Dynamics.cr3bp`](api.md#octavian.models.Dynamics.cr3bp) | [Earth–Moon CR3BP](https://github.com/GHevia/octavian/blob/dev/examples/composable/cislunar/29_earth_moon_cr3bp.py) |
| [Periodic orbits at a Jacobi value](examples/cislunar.md) | [`constraints.periodic_state`](api.md#octavian.constraints.periodic_state), [`constraints.jacobi_constant`](api.md#octavian.constraints.jacobi_constant) | [Jacobi targeted periodic orbit](https://github.com/GHevia/octavian/blob/dev/examples/composable/cislunar/33_jacobi_targeted_periodic_orbit.py) |
| [Periodic-orbit family continuation](examples/cislunar.md) | [`guesses.trajectory`](api.md#octavian.guesses.trajectory), Jacobi targeting | [Jacobi targeted periodic orbit family](https://github.com/GHevia/octavian/blob/dev/examples/composable/cislunar/34_jacobi_targeted_periodic_orbit_family.py) |

## Inspect and export results

| Task and guide | Python API | Example |
| --- | --- | --- |
| [RIC trajectory and time histories](tutorials/output-files.md) | [`solution.viz()`](api.md#octavian.results.solution.Solution.viz) | [Nonlinear relative rendezvous](https://github.com/GHevia/octavian/blob/dev/examples/composable/relative/19_nonlinear_relative_rendezvous.py) |
| [PNG, JPEG and desktop plots](tutorials/output-files.md) | [`save_trajectory_image`](api.md#octavian.viz.matplotlib.save_trajectory_image), [`octavian.viz.matplotlib`](api.md#octavian.viz.matplotlib) | [Matplotlib plots](https://github.com/GHevia/octavian/blob/dev/examples/outputs/02_matplotlib_plots.py) |
| [STK, OEM, BSP and CSV output](tutorials/output-files.md) | [`solution.export_ephemeris`](api.md#octavian.results.solution.Solution.export_ephemeris) | [Ephemeris files](https://github.com/GHevia/octavian/blob/dev/examples/outputs/01_ephemeris_files.py) |

## Spherical-harmonic gravity

Use `Perturbations(spherical_harmonics=SphericalHarmonics(...))` for fully normalized
zonal, tesseral, and sectoral gravity with explicit degree/order and body rotation.
The Python ASSET-expression backend and default C++ backend share the
same mission API. See [Spherical-Harmonic Gravity](tutorials/spherical-harmonics.md)
for coefficient conventions, example configuration, and native build instructions.
