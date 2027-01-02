# Example Capability Index

Find a task below and open its script in the **Example** column. To run it
locally, follow the [checkout instructions](../tutorials/getting-started.md#developer-and-contributor-installation).
For a visual starting point, [browse the gallery](index.md).

All public mission states use SI units unless an argument explicitly selects
another convention. The canonical cislunar example sets
`Dynamics.cr3bp(dimensional=False)`, so its inputs, equations, and solved
trajectory stay in CR3BP distance, velocity, and time units.

## Choose an API

| Need | Start here |
| --- | --- |
| A standard impulsive transfer or relative hop | [Quick API](quick.md) |
| Explicit coasts, burns, links, constraints, or force models | [Composable API](composable.md) |
| Propagation or coordinate analysis without a solve | [Quick propagation](quick.md#08-propagation-models) and the [propagation tutorial](../tutorials/propagation.md). |
| Portable ephemeris files or static trajectory plots | [Output examples](../tutorials/output-files.md) |
| A versioned JSON or YAML mission artifact | The [JSON and YAML tutorial](../tutorials/config-files.md). |

## Quick missions

| Task | Example | Capabilities |
| --- | --- | --- |
| Minimum complete transfer | [01 two impulse free time](https://github.com/GHevia/octavian/blob/dev/examples/quick/01_two_impulse_free_time.py) | Free time, two impulses, trajectory and diagnostics plots. |
| Add a departure coast | [02 two impulse precoast impulsive link](https://github.com/GHevia/octavian/blob/dev/examples/quick/02_two_impulse_precoast_impulsive_link.py) | Precoast, impulsive phase link, optimized departure time. |
| Compare objectives | [03 time tradeoff](https://github.com/GHevia/octavian/blob/dev/examples/quick/03_time_tradeoff.py) | Delta-v/time trade studies. |
| Sweep targets | [04 batch targets](https://github.com/GHevia/octavian/blob/dev/examples/quick/04_batch_targets.py) | Ordinary-Python batch execution. |
| Change central body | [05 sun centered transfer](https://github.com/GHevia/octavian/blob/dev/examples/quick/05_sun_centered_transfer.py) | Sun-centered scaling and dynamics. |
| Build a relative hop | [06 relative hop](https://github.com/GHevia/octavian/blob/dev/examples/quick/06_relative_hop.py) | Coast-burn-coast-burn relative sequence. |
| String relative transfers together | [07 relative transfer chain](https://github.com/GHevia/octavian/blob/dev/examples/quick/07_relative_transfer_chain.py) | Multiple transfers and intermediate coasts. |

## Earth-centered composable missions

| Task | Example | Capabilities |
| --- | --- | --- |
| Build a phase explicitly | [01 single phase terminal dv objective](https://github.com/GHevia/octavian/blob/dev/examples/composable/earth_centered/01_single_phase_terminal_dv_objective.py) | Mission, phase, state constraints, impulse variables, objective. |
| Link a continuous precoast | [02 precoast continuous link](https://github.com/GHevia/octavian/blob/dev/examples/composable/earth_centered/02_precoast_continuous_link.py) | Multiple phases and continuous state/time. |
| Insert an impulsive boundary | [03 precoast impulsive link](https://github.com/GHevia/octavian/blob/dev/examples/composable/earth_centered/03_precoast_impulsive_link.py) | Link maneuver and delta-v accounting. |
| Compare hard and soft arrival velocity | [04 terminal velocity hard vs objective](https://github.com/GHevia/octavian/blob/dev/examples/composable/earth_centered/04_terminal_velocity_hard_vs_objective.py) | Boundary constraints versus objective variables. |
| Plot maneuvers | [05 plot with maneuvers](https://github.com/GHevia/octavian/blob/dev/examples/composable/earth_centered/05_plot_with_maneuvers.py) | Interactive maneuver markers. |
| Form a three-burn transfer | [06 precoast impulsive link 3burn](https://github.com/GHevia/octavian/blob/dev/examples/composable/earth_centered/06_precoast_impulsive_link_3burn.py) | Three phases and three impulses. |
| Target orbital elements | [07 terminal orbital elements](https://github.com/GHevia/octavian/blob/dev/examples/composable/earth_centered/07_terminal_orbital_elements.py) | Semi-major axis, eccentricity, and inclination constraints. |

### Finite and low thrust

| Task | Example | Capabilities |
| --- | --- | --- |
| Use finite chemical burns and J2 | [08 chemical burn j2](https://github.com/GHevia/octavian/blob/dev/examples/composable/earth_centered/08_chemical_burn_j2.py) | Mass depletion, finite thrust, J2. |
| Compare impulses with finite burns | [09 impulse vs chemical burn](https://github.com/GHevia/octavian/blob/dev/examples/composable/earth_centered/09_impulse_vs_chemical_burn.py) | Model-fidelity comparison. |
| Add ephemeris third bodies | [10 sun moon perturbations](https://github.com/GHevia/octavian/blob/dev/examples/composable/earth_centered/10_sun_moon_perturbations.py) | 8×8 Earth harmonics, BSP-driven Sun/Moon gravity, and epoch handling. |
| Raise an orbit with low thrust | [11 low thrust orbit raise](https://github.com/GHevia/octavian/blob/dev/examples/composable/earth_centered/11_low_thrust_orbit_raise.py) | Low-thrust seed, throttle, propellant objective. |
| Raise an orbit and change its plane | [11b low thrust plane change](https://github.com/GHevia/octavian/blob/dev/examples/composable/earth_centered/11b_low_thrust_plane_change.py) | Equinoctial Q-law seed, inclination target, throttle/firing coloring. |
| Continue low thrust with perturbations | [11c low thrust perturbation continuation](https://github.com/GHevia/octavian/blob/dev/examples/composable/earth_centered/11c_low_thrust_perturbation_continuation.py) | Reuse solved mass/control histories through J2, 8×8 gravity, and Sun/Moon stages. |
| Target a circular equatorial orbit | [11d circular equatorial target](https://github.com/GHevia/octavian/blob/dev/examples/composable/earth_centered/11d_circular_equatorial_target.py) | Exact e=0 and i=0 targets, FPA, speed, and z/vz alternatives. |
| Propagate mean J2 elements | [11e mean element propagation](https://github.com/GHevia/octavian/blob/dev/examples/composable/earth_centered/11e_mean_element_propagation.py) | Paired osculating transforms, secular propagation, and numerical model comparison. |
| [Spiral from LEO to GEO](hero.md) | [11f leo to geo](https://github.com/GHevia/octavian/blob/dev/examples/composable/earth_centered/11f_leo_to_geo.py) | Continuous thrust, mass depletion, mesh refinement. |
| Choose thrust frames and attitude coordinates | [12 thrust frames and attitude](https://github.com/GHevia/octavian/blob/dev/examples/composable/earth_centered/12_thrust_frames_and_attitude.py) | Free vector, fixed direction, Euler angles, slew limits. |
| Add cannonball drag and SRP | [13 cannonball drag srp](https://github.com/GHevia/octavian/blob/dev/examples/composable/earth_centered/13_cannonball_drag_srp.py) | J2, exponential atmosphere, cannonball properties, BSP Sun. |

## Relative-motion composable missions

| Task | Example | Capabilities |
| --- | --- | --- |
| Solve and independently propagate CWH | [16 cwh relative rendezvous](https://github.com/GHevia/octavian/blob/dev/examples/composable/relative/16_cwh_relative_rendezvous.py) | CWH seed/propagation, RIC optimization, relative plots. |
| Enforce operational geometry | [17 cwh safety corridor](https://github.com/GHevia/octavian/blob/dev/examples/composable/relative/17_cwh_safety_corridor.py) | RIC component, keep-out, approach cone, solar lighting constraints. |
| Convert absolute and relative representations | [18 relative representations](https://github.com/GHevia/octavian/blob/dev/examples/composable/relative/18_relative_representations.py) | ECI/RIC histories, D'Amico and classical relative elements. |
| Use exact nonlinear relative dynamics | [19 nonlinear relative rendezvous](https://github.com/GHevia/octavian/blob/dev/examples/composable/relative/19_nonlinear_relative_rendezvous.py) | Unlinearized relative equations. |
| Add relative perturbations and solar geometry | [20 perturbed relative solar](https://github.com/GHevia/octavian/blob/dev/examples/composable/relative/20_perturbed_relative_solar.py) | Coupled absolute propagation, J2, Sun/Moon, phase angle. |
| Compare exact RIC formulations | [21 exact ric formulations](https://github.com/GHevia/octavian/blob/dev/examples/composable/relative/21_exact_ric_formulations.py) | Converted-to-inertial, nonlinear RIC, and coupled RIC. |
| Target D'Amico elements with free time | [22 damico free time target](https://github.com/GHevia/octavian/blob/dev/examples/composable/relative/22_damico_free_time_target.py) | Native quasi-nonsingular ROE constraints. |
| Transfer between safety ellipses | [23 safety ellipse transfer](https://github.com/GHevia/octavian/blob/dev/examples/composable/relative/23_safety_ellipse_transfer.py) | Solved-time pre/post coasts and relative phase links. |
| Insert finite burns | [24 relative finite burn coast](https://github.com/GHevia/octavian/blob/dev/examples/composable/relative/24_relative_finite_burn_coast.py) | Deputy finite-burn/coast chain and continuous mass. |
| Optimize a three-burn topology | [25 relative three burn transfer](https://github.com/GHevia/octavian/blob/dev/examples/composable/relative/25_relative_three_burn_transfer.py) | Independent relative phase times and an intermediate waypoint. |
| Propagate perturbed relative elements | [26 perturbed relative element propagation](https://github.com/GHevia/octavian/blob/dev/examples/composable/relative/26_perturbed_relative_element_propagation.py) | D'Amico propagation with J2/Sun and backward time. |
| Use differential cannonball properties | [27 cannonball drag srp](https://github.com/GHevia/octavian/blob/dev/examples/composable/relative/27_cannonball_drag_srp.py) | Chief/deputy drag and SRP differences. |
| Target classical relative elements | [28 classical relative elements](https://github.com/GHevia/octavian/blob/dev/examples/composable/relative/28_classical_relative_elements.py) | Native `[Δa, Δe, Δi, ΔΩ, Δω, ΔM]` propagation and constraints. |

## Cislunar composable missions

| Task | Example | Capabilities |
| --- | --- | --- |
| Learn the dimensional CR3BP API | [29 earth moon cr3bp](https://github.com/GHevia/octavian/blob/dev/examples/composable/cislunar/29_earth_moon_cr3bp.py) | Lagrange points, propagation, Jacobi constant, transforms, and plotting. |
| Solve a nondimensional periodic orbit | [30 canonical periodic orbit](https://github.com/GHevia/octavian/blob/dev/examples/composable/cislunar/30_canonical_periodic_orbit.py) | Canonical L1 seed, ASSET front/back periodicity, phase condition, canonical diagnostics. |
| Transfer between periodic-orbit families | [31 periodic orbit transfer](https://github.com/GHevia/octavian/blob/dev/examples/composable/cislunar/31_periodic_orbit_transfer.py) | L1 coast, departure impulse, free-time CR3BP transfer, L2 insertion and coast. |
| Re-target in a perturbed model | [32 high fidelity recapture](https://github.com/GHevia/octavian/blob/dev/examples/composable/cislunar/32_high_fidelity_recapture.py) | BSP Moon alignment, synodic/inertial conversion, J2, Sun/Moon gravity, SRP. |
| Select a periodic orbit by invariant | [33 jacobi targeted periodic orbit](https://github.com/GHevia/octavian/blob/dev/examples/composable/cislunar/33_jacobi_targeted_periodic_orbit.py) | Canonical Jacobi target, ASSET front/back periodicity, free initial state and period. |
| Continue a periodic-orbit family | [34 jacobi targeted periodic orbit family](https://github.com/GHevia/octavian/blob/dev/examples/composable/cislunar/34_jacobi_targeted_periodic_orbit_family.py) | Dense solved-trajectory seeds, retained phase condition, narrow period continuation. |

Read [Designing In The Cislunar Regime](cislunar.md) before adapting the last
three examples. It explains where canonical and SI units meet, what
``periodic_state`` constrains, and why the perturbed example is a model
handoff rather than a perturbed CR3BP periodic orbit.

## Configuration and output

| Task | Example | Capabilities |
| --- | --- | --- |
| Compare propagation entry points | [08 propagation models](https://github.com/GHevia/octavian/blob/dev/examples/quick/08_propagation_models.py) | Two-body, CWH, exact RIC, coupled relative, ROE, and CR3BP analysis histories. |
| Load a declarative mission | [01 two impulse transfer](https://github.com/GHevia/octavian/blob/dev/examples/config/01_two_impulse_transfer.json) | Versioned config schema and the same public mission objects. |
| Export a solved trajectory | [01 ephemeris files](https://github.com/GHevia/octavian/blob/dev/examples/outputs/01_ephemeris_files.py) | STK `.e`, CCSDS OEM, SPICE BSP/SPK, and CSV. |
| Save or display static plots | [02 matplotlib plots](https://github.com/GHevia/octavian/blob/dev/examples/outputs/02_matplotlib_plots.py) | 2D/3D Matplotlib figures, PNG/JPEG output, diagnostics, and GUI display. |

The focused [Quick API](quick.md) and [Composable API](composable.md) pages
explain the declarations used by each family. The
[API Reference](../api.md) is the definitive inventory of public call
signatures and docstrings.

## Spherical-harmonic gravity

| Task | Example | Capabilities |
| --- | --- | --- |
| Solve a finite-burn transfer with J2 | [08 chemical burn j2](https://github.com/GHevia/octavian/blob/dev/examples/composable/earth_centered/08_chemical_burn_j2.py) | C++ degree 2/order 0 Earth field in coast and powered phases. |
| Optimize with harmonics and third bodies | [10 sun moon perturbations](https://github.com/GHevia/octavian/blob/dev/examples/composable/earth_centered/10_sun_moon_perturbations.py) | 8×8 EGM2008 plus Sun/Moon gravity and impulsive maneuvers. |
| Quickly propagate a perturbed orbit | [14 high fidelity propagation](https://github.com/GHevia/octavian/blob/dev/examples/composable/earth_centered/14_high_fidelity_propagation.py) | Six hours of 8×8 Earth gravity and Sun/Moon perturbations with `propagate.inertial`. |
| Use ASSET ODEs directly | [15 spherical harmonics](https://github.com/GHevia/octavian/blob/dev/examples/composable/earth_centered/15_spherical_harmonics.py) | Point-mass, J2, and EGM2008 comparison; PNG and CSV outputs. |

Developer performance measurements live in
`native/spherical_harmonics/runtime_comparison.py`; they time native/Python
forces, derivatives, and integration separately.
See the [gravity tutorial](../tutorials/spherical-harmonics.md) for coefficient
meaning, validation coverage, degree limits, and native installation.
