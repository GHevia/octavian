# Composable API examples

Start with [`Mission`](../api.md#octavian.mission.Mission) and
[`Phase`](../api.md#octavian.phase.Phase) when you need to specify the
sequence of coasts and burns yourself. Each script declares the dynamics,
constraints, variables, links and objectives before solving and reporting
the result. Run commands from the [repository root](../tutorials/getting-started.md#developer-and-contributor-installation).

Choose a starting point by reference frame.

| Folder | Focus |
| --- | --- |
| `examples/composable/earth_centered/` | [Earth-centered transfers](#01-single-phase-terminal-delta-v-objective), perturbations and powered flight. |
| `examples/composable/relative/` | [Chief-centered missions](#16-cwh-relative-rendezvous), relative elements and finite burns. |
| `examples/composable/cislunar/` | [Earth–Moon propagation](#29-earthmoon-cr3bp), optimization and rotating frames. |

You can read the scripts from top to bottom. Repeated cases use loops.
Example 34 groups the correction for each orbit in `solve_family_member`.
The tests run the scripts directly and keep numerical regression fixtures in `tests/`.

Earth-centered examples 01, 02, 03, 05, 06, 08, and 11 use `propagate.inertial`
to overlay departure and target reference orbits. The history spans one nominal
Keplerian period computed from each boundary state. Example 08 enables the
same J2 perturbation as its mission. Examples 01, 02, 03, 05, and 06 also save
XY PNGs with the same references (the HTML filename with a `.png` suffix;
example 05 uses its raw-maneuver filename).

## Shared composable API terms

| Setting | What it controls |
| --- | --- |
| `Mission(phases=[...])` | The complete optimization problem. |
| `Phase(...)` | One segment of the trajectory. |
| `mode="coast"` | Ballistic two-body or perturbed coast dynamics. |
| `mode="finite_thrust"` | Finite-thrust dynamics with mass and vector-throttle controls; in relative missions only the deputy is powered. |
| `mode="chemical_burn"` | Compatibility spelling for a chemical finite-thrust phase. |
| `mode="low_thrust"` | Finite-thrust dynamics with an integrated low-thrust seed workflow. |
| `mode="relative_coast"` | Coast dynamics in the selected chief-centered relative formulation. |
| `previous=...` | Connects a phase to the phase before it. |
| `link=links.continuous()` | Enforces continuous position, velocity, and time at the boundary. |
| `link=links.impulsive()` | Enforces continuous position and time while allowing velocity to jump. |
| `constraints.state(..., where="Front" or "Back")` | Fixes boundary state information. |
| `constraints.state_component(...)` | Targets one Cartesian component directly in the phase frame. |
| `constraints.periodic_state(...)` | Equates selected Cartesian components at the front and back of one phase. |
| `constraints.jacobi_constant(...)` | Targets the dimensional or canonical CR3BP invariant directly. |
| `constraints.min_radius(..., where="Path")` | Keeps the trajectory above a radius floor along the phase. |
| `variables.ImpulsiveDeltaV(...)` | Exposes a boundary velocity jump as a decision variable and maneuver. |
| `objectives.minimize_total_delta_v()` | Minimizes the sum of declared impulsive delta-v terms. |
| `objectives.minimize_propellant()` | Maximizes final mass after the last powered phase. |

## 01: Single-phase terminal delta-v objective

[01_single_phase_terminal_dv_objective.py](https://github.com/GHevia/octavian/blob/dev/examples/composable/earth_centered/01_single_phase_terminal_dv_objective.py)

Run:

```bash
python examples/composable/earth_centered/01_single_phase_terminal_dv_objective.py
```

Capability showcased:

- One coast phase.
- Front and back impulsive delta-v variables.
- Terminal velocity relaxed into a delta-v objective while terminal position remains fixed.
- Hohmann-style circular transfer used by the regression tests.
- Full departure and target orbits from `propagate.inertial`, overlaid as
  dashed references in both HTML and the planar PNG.

Important choices:

| Code | Purpose |
| --- | --- |
| `constraints.state(initial_state, where="Front")` | Fixes the departure Cartesian state. |
| `constraints.state(target_state, where="Back")` | Fixes the target position and supplies target velocity. |
| `ImpulsiveDeltaV(where="Front")` | Allows a departure burn. |
| `ImpulsiveDeltaV(where="Back")` | Relaxes terminal velocity and charges the arrival burn. |
| `lambert_grid_size=60` | Seeds the coast arc with a Lambert search. |
| `nrevs_to_try=(0,)` | Keeps the solve on the direct transfer family. |

Expected outputs:

- `traj_composable_hohmann_terminal_dv_objective.html`
- `traj_composable_hohmann_terminal_dv_objective.png` (XY projection)

## 02: Precoast with continuous link

[02_precoast_continuous_link.py](https://github.com/GHevia/octavian/blob/dev/examples/composable/earth_centered/02_precoast_continuous_link.py)

Run:

```bash
python examples/composable/earth_centered/02_precoast_continuous_link.py
```

Capability showcased:

- Explicit precoast and transfer phases.
- Continuous phase boundary.
- No link maneuver.

Important choices:

| Code | Purpose |
| --- | --- |
| `precoast` phase | Propagates from the initial state before transfer. |
| `variables.ImpulsiveDeltaV(where="Front")` on precoast | Allows an initial departure adjustment. |
| `previous=precoast` | Orders the transfer after the precoast. |
| `link=links.continuous()` | Forces the transfer to start exactly where and how the precoast ends. |
| `ImpulsiveDeltaV(where="Back")` | Allows only a terminal arrival burn on the transfer phase. |

Expected output: `traj_composable_precoast_continuous_link.html`.

## 03: Precoast with impulsive link

[03_precoast_impulsive_link.py](https://github.com/GHevia/octavian/blob/dev/examples/composable/earth_centered/03_precoast_impulsive_link.py)

Run:

```bash
python examples/composable/earth_centered/03_precoast_impulsive_link.py
```

Capability showcased:

- Explicit precoast and transfer phases.
- Impulsive phase boundary.
- Link maneuver marker and objective contribution.

Important choices:

| Code | Purpose |
| --- | --- |
| `link=links.impulsive()` | Allows velocity to jump between precoast and transfer. |
| `ImpulsiveDeltaV(where="Front")` on transfer | Declares the link velocity jump as a burn. |
| `ImpulsiveDeltaV(where="Back")` on transfer | Declares the terminal arrival burn. |
| no impulse variable on precoast | Keeps the precoast ballistic from the fixed initial state. |

Expected output: `traj_composable_precoast_impulsive_link.html`.

## 04: Hard terminal velocity versus objective

[04_terminal_velocity_hard_vs_objective.py](https://github.com/GHevia/octavian/blob/dev/examples/composable/earth_centered/04_terminal_velocity_hard_vs_objective.py)

Run:

```bash
python examples/composable/earth_centered/04_terminal_velocity_hard_vs_objective.py
```

Capability showcased:

- Same geometry solved two ways.
- Hard terminal state constraint.
- Terminal delta-v objective formulation.
- Clear distinction between a required terminal velocity and a velocity target that can be bought with delta-v.

Important choices:

| Code | Purpose |
| --- | --- |
| `terminal_is_objective=False` | Keeps terminal velocity as a hard constraint. |
| `terminal_is_objective=True` | Adds `ImpulsiveDeltaV(where="Back")`, relaxing terminal velocity into a cost. |
| `tof_bounds = (0.5 * tof_guess, 1.5 * tof_guess)` | Centers the solve around a known circular coast time. |
| printed velocity error | Shows whether terminal velocity was exactly enforced or reached through an objective. |

Expected output:

- `traj_composable_terminal_velocity_hard.html`.
- `traj_composable_terminal_velocity_objective.html`.

## 05: Plotting maneuver markers

[05_plot_with_maneuvers.py](https://github.com/GHevia/octavian/blob/dev/examples/composable/earth_centered/05_plot_with_maneuvers.py)

Run:

```bash
python examples/composable/earth_centered/05_plot_with_maneuvers.py
```

Capability showcased:

- Plotly HTML output with maneuver markers.
- Raw marker placement versus snapped-to-trajectory marker placement.
- Minimum-radius path constraint included in the transfer.

Important choices:

| Code | Purpose |
| --- | --- |
| `constraints.min_radius(r_min_m, where="Path")` | Keeps the path above the configured altitude floor. |
| `Maneuver(r_m=traj[index, :3].copy(), ...)` | Moves maneuver markers to the nearest plotted trajectory sample for cleaner visuals. |
| `save_trajectory_html(..., maneuvers=...)` | Writes an inspectable plot with burn markers. |

Expected output:

- `traj_plot_maneuvers_raw.html`.
- `traj_plot_maneuvers_snapped.html`.

## 06: Precoast plus two transfers with three burns

[06_precoast_impulsive_link_3burn.py](https://github.com/GHevia/octavian/blob/dev/examples/composable/earth_centered/06_precoast_impulsive_link_3burn.py)

Run:

```bash
python examples/composable/earth_centered/06_precoast_impulsive_link_3burn.py
```

Capability showcased:

- Three phases.
- Two impulsive links.
- Terminal impulse.
- Minimum-altitude path constraint.

Important choices:

| Code | Purpose |
| --- | --- |
| `tof_is_relative=True` | Interprets each phase time bound as a duration rather than an absolute mission time. |
| `transfer1` and `transfer2` | Split the transfer into two optimized coast arcs. |
| impulsive links on both transfer phases | Create two interior maneuver opportunities. |
| `ImpulsiveDeltaV(where="Back")` on `transfer2` | Adds the terminal burn, bringing the total to three burns. |

Expected output: `traj_composable_precoast_impulsive_link_3burn.html`.

## 07: Terminal orbital-element constraints

[07_terminal_orbital_elements.py](https://github.com/GHevia/octavian/blob/dev/examples/composable/earth_centered/07_terminal_orbital_elements.py)

Run:

```bash
python examples/composable/earth_centered/07_terminal_orbital_elements.py
```

Capability showcased:

- Target semi-major axis, eccentricity, and inclination directly.
- Cartesian terminal state used as a guess anchor.
- Comparison between one terminal impulse and two terminal impulse variables.

Important choices:

| Code | Purpose |
| --- | --- |
| `classical_to_cartesian(...)` | Builds a Cartesian seed from the target orbital elements. |
| `constraints.semi_major_axis(...)` | Targets orbit size at the end of the phase. |
| `constraints.eccentricity(...)` | Targets orbit shape at the end of the phase. |
| `constraints.inclination_deg(...)` | Targets orbital plane tilt at the end of the phase. |
| `use_terminal_burn` | Reports one- and two-impulse local formulations; use it to compare feasible solutions, not to prove global objective ordering. |

The HTML and 3D PNG overlay the actual one-impulse trajectory as a dashed
reference alongside the two-impulse solution. The Cartesian seed anchor is not
used as a target-orbit reference: its orientation is unconstrained and may
change during optimization.

Expected outputs: `traj_composable_terminal_orbital_elements.html` and
`traj_composable_terminal_orbital_elements.png`.

## 08: Chemical burn with J2

[08_chemical_burn_j2.py](https://github.com/GHevia/octavian/blob/dev/examples/composable/earth_centered/08_chemical_burn_j2.py)

Run:

```bash
python examples/composable/earth_centered/08_chemical_burn_j2.py
```

Capability showcased:

- Burn-coast-burn structure.
- Finite chemical burn phases.
- Mass depletion state.
- Three thrust-direction controls.
- C++ EGM2008 degree 2/order 0 (J2 only) in every coast and burn phase.
- Explicit propellant objective and powered-phase mass reporting.

The compiler does not require this exact three-phase shape. A finite-thrust
phase can stand alone, and longer powered/coast chains carry mass continuously
from the first powered phase through the last.

The same coast and burn EOM path supports `Perturbations(moon=True, sun=True)`
when the mission sets `initial_epoch`; Octavian samples the bundled reduced
DE440 Sun/Moon ephemeris in `ECI_TOD` into ASSET interpolation tables.

Expected output: `traj_composable_chemical_burn_j2.html`.

## 09: Impulsive reference versus chemical burn

[09_impulse_vs_chemical_burn.py](https://github.com/GHevia/octavian/blob/dev/examples/composable/earth_centered/09_impulse_vs_chemical_burn.py)

Run:

```bash
python examples/composable/earth_centered/09_impulse_vs_chemical_burn.py
```

Capability showcased:

- Impulsive transfer reference.
- Propellant-minimizing finite burns, compared at the same total flight time.
- Side-by-side comparison of idealized and chemical-burn workflows.

Important choices:

| Code | Purpose |
| --- | --- |
| `COAST_BOUNDS_S` | Bounds only the unpowered phase; total flight time includes both burns. |
| `select_best_lambert_seed(tmin_s=tf, tmax_s=tf, ...)` | Compares impulsive branches at the solved finite-burn flight time. |
| `kepler_dense_guess(...)` | Builds a plot trajectory for the impulsive reference. |
| `objectives.minimize_propellant()` | Minimizes propellant consumption in the finite-burn solve. |
| `chemical_mission.solve()` | Solves the finite burn-coast-burn mission with a finer mesh and adaptive refinement. |
| `chemical_burns` summaries | Sum the per-burn rocket-equation delta-v, `Isp * g0 * log(m_initial / m_final)`. |
| 20% comparison guard | Rejects non-finite values or an excessive difference for this example. |

The comparison uses the same initial state, target state, and final time. A
coarse Lambert time grid can miss a low-cost arrival time, so its best seed
is not a reliable baseline for a separately optimized finite-burn trajectory.
The reference now uses the solved total flight time exactly, with no fabricated
delta-v or straight-line fallback if Lambert fails. The 20% check is a
regression check for this configured example, not a universal bound on finite-burn losses.

Expected output:

- `traj_composable_impulse_reference.html`.
- `traj_composable_chemical_reference.html`.
- `traj_composable_chemical_reference.png` (XY projection).

The chemical-transfer HTML and PNG overlay the Lambert reference as a dashed
curve at the same total flight time, allowing both paths to be compared in a
common frame. Their close overlap is expected for this short-burn case.

## 10: 8×8 Earth gravity, Moon, and Sun

[10_sun_moon_perturbations.py](https://github.com/GHevia/octavian/blob/dev/examples/composable/earth_centered/10_sun_moon_perturbations.py)

Run:

```bash
python examples/composable/earth_centered/10_sun_moon_perturbations.py
```

Capability showcased:

- Optimized transfer with C++ 8×8 EGM2008, Moon, and Sun gravity.
- `Mission.initial_epoch` driving Sun/Moon ephemeris table generation.
- The bundled reduced DE440 Earth-centered Sun/Moon BSP in the `ECI_TOD` frame.

Important choices:

| Code | Purpose |
| --- | --- |
| `Perturbations(spherical_harmonics=SphericalHarmonics.earth(degree=8), moon=True, sun=True)` | Combines Earth harmonics with third-body gravity. |
| `Mission(initial_epoch=...)` | Defines the start date for SPICE ephemeris sampling. |
| `third_body_table_step_s=600.0` | Sets the Sun/Moon interpolation sample spacing. |
| `ImpulsiveDeltaV(where="Front"/"Back")` | Lets the optimizer satisfy the endpoint geometry while reporting the required burns. |

Expected output: `traj_composable_sun_moon_perturbations.html`.

## 11: Low-thrust orbit raise

[11_low_thrust_orbit_raise.py](https://github.com/GHevia/octavian/blob/dev/examples/composable/earth_centered/11_low_thrust_orbit_raise.py)

This example demonstrates a dynamics-integrated spiral seed, free terminal
orbital phase, propellant optimization, and inertial diagnostics for Cartesian
state, radius, speed, and osculating elements. A 100 mN thruster raises a 23 kg
vehicle from 7,000 to 8,000 km in a 36–36.2 hour arrival window. A 200-segment
LGL5 mesh resolves the longer transfer. Arrival semi-major axis and circularity
are equality targets, rather than broad orbital-element bands. Zero eccentricity
uses the nonsingular FPA/circular-speed formulation.

## 11b: Low-thrust plane change

[Raise the orbit while changing its inclination](https://github.com/GHevia/octavian/blob/dev/examples/composable/earth_centered/11b_low_thrust_plane_change.py)
with a 100 mN thruster. The [Q-law guess](../tutorials/thrust-control.md#low-thrust-q-law-guesses-and-firing-plots)
provides a starting trajectory for the plane change.

## 11c: Low-thrust perturbation continuation

[11c_low_thrust_perturbation_continuation.py](https://github.com/GHevia/octavian/blob/dev/examples/composable/earth_centered/11c_low_thrust_perturbation_continuation.py)

Solve a 100 mN orbit raise and 2° plane change in two-body dynamics, then reuse
the full solution through J2, 8×8 EGM2008, and 8×8 plus Sun/Moon stages.
`Solution.trajectory_guess()` retains solved mass and controls as well as
Cartesian state and time. The configured 160-segment LGL5 mesh stays fixed
throughout the continuation instead of growing with dense output samples.
The final transfer includes every perturbation in optimization; the initial
Q-law seed remains a two-body calculation.

The epoch, central GM, spacecraft, and endpoint targets remain fixed across
stages. Terminal semi-major axis, eccentricity, and inclination describe the
osculating arrival orbit; circularity is an equality target in every stage.
The two-body reference curves in the plots illustrate
the target geometry rather than a stationary orbit under perturbations.

Expected output:

- `traj_low_thrust_perturbation_continuation_throttle.html`
- `traj_low_thrust_perturbation_continuation_firing.html`
- `diagnostics_low_thrust_perturbation_continuation.html`
- `propulsion_low_thrust_continuation.html` and `.csv` show solved mass/throttle histories.
- `low_thrust_optimization_duals.npz` pairs native optimization states and ASSET costates.

## 11d: Circular equatorial arrival

[Target a 7,200 km circular orbit](https://github.com/GHevia/octavian/blob/dev/examples/composable/earth_centered/11d_circular_equatorial_target.py)
from an initial inclination of 1°. Compare the [equivalent Cartesian and orbital conditions](../tutorials/thrust-control.md#exact-circular-and-equatorial-arrival-targets)
when eccentricity and inclination both vanish.

## 11e: Mean and osculating J2 elements

[Example 11e](https://github.com/GHevia/octavian/blob/dev/examples/composable/earth_centered/11e_mean_element_propagation.py) demonstrates the [mean-element propagator and transforms](../tutorials/propagation.md#mean-elements-and-short-period-reconstruction).
Start with `MeanElements.from_classical` in meters and degrees. The script
compares a mean circular J2 orbit with Cartesian numerical propagation and
plots osculating element oscillations and accumulated model error. It is an
unpowered analysis example alongside the low-thrust targeting examples.

## 11f: LEO to GEO

The [GEO spiral](hero.md) uses a tangential initial guess, then refines
the mesh and reuses the solved controls. Compare the terminal constraints
with an independent replay of the commanded thrust.

## 12: Thrust frames and kinematic attitude

[12_thrust_frames_and_attitude.py](https://github.com/GHevia/octavian/blob/dev/examples/composable/earth_centered/12_thrust_frames_and_attitude.py)

This finite-thrust arc expresses yaw, pitch, and roll relative to the
spacecraft RIC frame. The body +X axis supplies the thrust direction while the
optimizer chooses scalar throttle and bounded Euler rates. The solution
reports physical angle and rate histories without introducing rotational
torques or a full six-degree-of-freedom model.

Change `ThrustControl.euler(...)` to `ThrustControl.vector(frame="ric")` for a
free RIC vector-throttle, or to
`ThrustControl.fixed([0, 1, 0], frame="ric")` for an always-in-track
direction.

Expected output:

- `traj_composable_thrust_frames_and_attitude.html`

## 13: Inertial cannonball drag and SRP

[13_cannonball_drag_srp.py](https://github.com/GHevia/octavian/blob/dev/examples/composable/earth_centered/13_cannonball_drag_srp.py)

This example propagates a nominal two-body quarter orbit, then uses that
endpoint as an ASSET recapture target under Earth J2, a co-rotating
exponential atmosphere, and BSP-driven solar radiation pressure. The
spacecraft's `Cannonball` declaration keeps drag and optical properties with
the vehicle, while front/back impulses expose the force-model correction.

Expected outputs:

- `traj_inertial_cannonball_drag_srp.html`
- `diagnostics_inertial_cannonball_drag_srp.html`

## 14: High-fidelity propagation

[14_high_fidelity_propagation.py](https://github.com/GHevia/octavian/blob/dev/examples/composable/earth_centered/14_high_fidelity_propagation.py)

Propagate six hours with C++ 8×8 EGM2008 and Sun/Moon gravity using
`propagate.inertial`. No optimization setup is needed. The script explicitly
sets the epoch, Earth prime-meridian angle, integration step, and ephemeris
spacing, then saves `traj_composable_high_fidelity_propagation.html`.
Earth orientation is uniform Z rotation; this example does not include tides,
drag, SRP, or a full terrestrial frame transform.

## 15: Compare Earth gravity models

[15_spherical_harmonics.py](https://github.com/GHevia/octavian/blob/dev/examples/composable/earth_centered/15_spherical_harmonics.py)

Use the public `TwoBodyECI` and `PerturbedECI` ASSET ODEs directly to compare
point-mass, J2-only, and 8×8 EGM2008 propagation. The figure and CSV show how
higher-degree terms change the orbit. Edit the degree/order to explore the
packaged field through 200×200.

## 16: CWH relative rendezvous

[16_cwh_relative_rendezvous.py](https://github.com/GHevia/octavian/blob/dev/examples/composable/relative/16_cwh_relative_rendezvous.py)

Run:

```bash
conda run -n octavian-dev python examples/composable/relative/16_cwh_relative_rendezvous.py
```

Capability showcased:

- Chief-centered LVLH/RTN state and result metadata.
- CWH dynamics derived from a 400 km circular Earth orbit.
- Analytic CWH position-targeted initial guess.
- Optimized departure and arrival impulses for a one-kilometer rendezvous.

Important choices:

| Code | Purpose |
| --- | --- |
| `Dynamics.cwh(...)` | Couples mean motion, LVLH frame, and relative scaling. |
| `mode="relative_coast"` | Selects the relative coast phase semantics. |
| relative `constraints.state(...)` | Fixes deputy state values in meters and meters per second. |
| front/back `impulsive_delta_v` | Frees boundary velocities and reports both maneuvers. |

The example writes an interactive 3D
`traj_composable_cwh_relative_rendezvous.html` and a static, planar
`traj_composable_cwh_relative_rendezvous.png`. Both use explicit relative axes,
a chief marker at the origin, and the optimized impulse markers. A dashed
analytical rendezvous at the nominal 1800-second duration provides a spatial
comparison with the free-time optimized transfer.

## 17: CWH safety corridor

[17_cwh_safety_corridor.py](https://github.com/GHevia/octavian/blob/dev/examples/composable/relative/17_cwh_safety_corridor.py)

Run:

```bash
conda run -n octavian-dev python examples/composable/relative/17_cwh_safety_corridor.py
```

Capability showcased:

- A 75 m spherical keep-out zone around the chief.
- A one-sided 30° approach cone along the negative LVLH y axis.
- An 85°–121° angle bound to a fixed illumination direction.
- Geometry-aware CWH seed selection and post-solve satisfaction reporting.

The unconstrained minimum-delta-v arc falls outside the 30° corridor. The
constraint therefore moves the optimized transfer to the cone boundary,
demonstrating that the geometry changes the solution rather than only checking
it afterward.

## 18: Relative representations

[18_relative_representations.py](https://github.com/GHevia/octavian/blob/dev/examples/composable/relative/18_relative_representations.py)

This optimizer-free example builds a chief ECI state and deputy RIC state,
converts RIC to absolute ECI and back, and moves between D'Amico and classical
relative orbital elements. It also demonstrates vectorized absolute/RIC
history conversion and the chief frame's RIC angular velocity. It is the
representation layer used by both CWH and nonlinear missions.

## 19: Nonlinear relative rendezvous

[19_nonlinear_relative_rendezvous.py](https://github.com/GHevia/octavian/blob/dev/examples/composable/relative/19_nonlinear_relative_rendezvous.py)

`Dynamics.relative(..., propagation_mode="coupled_eci")` propagates chief and deputy as two exact
central-gravity states. CWH supplies only the initial guess. Public boundary
states, keep-out geometry, maneuvers, the trajectory, and diagnostics remain
in RIC.

Expected outputs:

- `traj_composable_nonlinear_relative_rendezvous.html`
- `diagnostics_composable_nonlinear_relative_rendezvous.html`

## 20: Perturbed relative solar geometry

[20_perturbed_relative_solar.py](https://github.com/GHevia/octavian/blob/dev/examples/composable/relative/20_perturbed_relative_solar.py)

This extends example 19 with differential J2 and solar gravity. The
solar-phase constraint uses the SPICE BSP at `Mission.initial_epoch`; it is
evaluated from the propagated chief/deputy state and the actual chief-to-Sun
line. The diagnostics file includes solar phase angle over time.

| Code | Purpose |
| --- | --- |
| `Dynamics.relative(chief_initial_state_eci=...)` | Selects full coupled nonlinear propagation. |
| `Perturbations(j2=True, sun=True)` | Applies the same force model independently to chief and deputy. |
| `constraints.solar_phase_angle(...)` | Bounds the changing relative-position/Sun angle. |

## 21: Exact RIC formulations

[21_exact_ric_formulations.py](https://github.com/GHevia/octavian/blob/dev/examples/composable/relative/21_exact_ric_formulations.py)

This optimizer-free comparison propagates the exact six-state circular-chief
RIC equations and an independent coupled chief/deputy two-body model. It also
shows the explicit `"nonlinear_ric"` and `"coupled_ric"` dynamics declarations.
The first is the nonlinear equation from which CWH is linearized; the second
stacks a propagated chief ECI state with the deputy's RIC state and also
supports eccentric chiefs.

## 22: Native D'Amico free-time target

[22_damico_free_time_target.py](https://github.com/GHevia/octavian/blob/dev/examples/composable/relative/22_damico_free_time_target.py)

This phase propagates D'Amico relative orbital elements directly. A six-element
Front constraint fixes the initial orbit, while a scalar `delta_lambda` Back
constraint selects the arrival time within `tof_bounds_s`. The Cartesian RIC
states are only seed anchors—the target never becomes an absolute-state
constraint. After the solve, analytic two-body propagation adds six-minute
coasts before and after the optimized interval. Those coasts are not optimizer
phases; they are stitched to the RIC history for the trajectory and diagnostic
plots and colored separately through `phase_segments`.

Expected outputs:

- `traj_composable_damico_free_time.html`
- `diagnostics_composable_damico_free_time.html`

## 23: Safety-ellipse ROE transfer

[23_safety_ellipse_transfer.py](https://github.com/GHevia/octavian/blob/dev/examples/composable/relative/23_safety_ellipse_transfer.py)

This example defines both boundary orbits with D'Amico relative orbital
elements and converts them to RIC seed/target states at nominal chief epochs.
A free initial coast is followed by a separately free two-impulse transfer.
Both phases use `tof_is_relative=True`, exact `coupled_eci` propagation,
differential J2 and solar gravity, and a SPICE solar-phase constraint.

The ephemeris tables cover the cumulative absolute upper mission time plus
`third_body_table_margin_s`; relative phase bounds are not mistaken for
absolute Back times.

Analysis-only pre- and post-coasts are propagated from the solved absolute
chief/deputy boundary histories. The terminal coast applies the optimized
arrival impulse first, so neither coast is anchored to the nominal conversion
state used before the solve.

Expected outputs:

- `traj_safety_ellipse_transfer.html`
- `diagnostics_safety_ellipse_transfer.html`

## 24: Relative finite burn–coast–burn

[24_relative_finite_burn_coast.py](https://github.com/GHevia/octavian/blob/dev/examples/composable/relative/24_relative_finite_burn_coast.py)

This example composes two exact deputy finite burns around a five-minute
relative coast. `Dynamics.relative(..., propagation_mode="coupled_eci")`
propagates both absolute spacecraft states, applies thrust and mass depletion
only to the deputy, and reports the complete solution in RIC. The coast carries
deputy mass continuously between the powered phases.

Expected outputs:

- `traj_composable_relative_finite_burn_coast.html`
- `diagnostics_composable_relative_finite_burn_coast.html`

## 25: Relative three-burn transfer

[25_relative_three_burn_transfer.py](https://github.com/GHevia/octavian/blob/dev/examples/composable/relative/25_relative_three_burn_transfer.py)

This example exposes the phase topology used for a three-burn design: an
initial natural coast, a departure impulse, a free intermediate impulse at a
RIC position waypoint, and a terminal arrival impulse. Every phase duration is
bounded independently with `tof_is_relative=True`.

CWH keeps the broad design-space example fast and readable. Replace its shared
`Dynamics.cwh(...)` declaration with `Dynamics.relative(...)` to refine the
same phases using exact nonlinear coupled propagation and optional
perturbations.

Expected outputs:

- `traj_composable_relative_three_burn.html`
- `diagnostics_composable_relative_three_burn.html`

## 26: Perturbed relative-element propagation

[26_perturbed_relative_element_propagation.py](https://github.com/GHevia/octavian/blob/dev/examples/composable/relative/26_perturbed_relative_element_propagation.py)

This optimizer-free example starts from D'Amico relative orbital elements and
compares analytical two-body drift with numerical J2 and solar propagation.
For the perturbed case, Octavian constructs the absolute deputy state,
propagates chief and deputy under the same force-model declarations, then
reconstructs osculating ROEs and RIC histories.

The same API accepts backward time histories when zero is the final sample,
which is useful for drawing pre-transfer coasts from an element boundary.

Expected outputs:

- `traj_perturbed_relative_elements.html`
- `diagnostics_perturbed_relative_elements.html`

## 27: Differential cannonball drag and SRP

[27_cannonball_drag_srp.py](https://github.com/GHevia/octavian/blob/dev/examples/composable/relative/27_cannonball_drag_srp.py)

This optimizer-free example assigns different drag and optical properties to
the chief and deputy, then propagates D'Amico initial conditions with J2,
exponential atmospheric drag, and BSP-driven solar radiation pressure. The
same coupled absolute force model reconstructs both osculating relative
elements and the plotted RIC history.

The example also shows the `Dynamics.relative(..., chief_spacecraft=...)`
declaration used by composable coasts and relative finite burns. SRP samples
the Sun independently of solar third-body gravity.

Expected outputs:

- `traj_cannonball_drag_srp.html`
- `diagnostics_cannonball_drag_srp.html`

## 28: Classical relative-element targeting

[28_classical_relative_elements.py](https://github.com/GHevia/octavian/blob/dev/examples/composable/relative/28_classical_relative_elements.py)

This is example 22's classical-difference counterpart. The optimizer
propagates `[Δa, Δe, Δi, ΔΩ, Δω, ΔM]` as its native layout, fixes all six
initial relative elements, leaves time free, and directly targets terminal
relative mean anomaly without converting the constraint to an absolute state.

Expected outputs:

- `traj_classical_relative_elements.html`
- `diagnostics_classical_relative_elements.html`

## 29: Earth–Moon CR3BP

[29_earth_moon_cr3bp.py](https://github.com/GHevia/octavian/blob/dev/examples/composable/cislunar/29_earth_moon_cr3bp.py)

This example builds the dimensional Earth–Moon CR3BP system, propagates near
L1, reports Jacobi drift, converts the terminal state to Earth-centered
inertial axes, and uses a CR3BP-specific plot focused on L1. The Earth, Moon,
and L1 remain independently selectable legend items.

Expected output:

- `traj_composable_earth_moon_cr3bp.html`

## 30: Canonical L1 periodic orbit

[30_canonical_periodic_orbit.py](https://github.com/GHevia/octavian/blob/dev/examples/composable/cislunar/30_canonical_periodic_orbit.py)

This example starts from a conventional nondimensional L1 planar Lyapunov
seed and selects `Dynamics.cr3bp(dimensional=False)`, so ASSET evaluates the
canonical equations directly. It applies a front/back Cartesian equality with
`constraints.periodic_state()`, and uses native synodic component constraints
to select the orbit family member and symmetry-plane crossing. The returned
trajectory is already in DU, VU, and TU for period, closure, and Jacobi
diagnostics.

Expected outputs:

- `traj_canonical_L1_periodic_orbit.html`
- `traj_canonical_L1_periodic_orbit.png` (synodic XY projection)
- `diagnostics_canonical_L1_periodic_orbit.html`

## 31: Transfer between periodic orbits

[31_periodic_orbit_transfer.py](https://github.com/GHevia/octavian/blob/dev/examples/composable/cislunar/31_periodic_orbit_transfer.py)

The mission is an explicit three-phase L1 coast, free-time transfer, and L2
coast. Impulsive links create the departure and insertion maneuvers, and the
CR3BP plot overlays full L1/L2 reference orbits while coloring the optimized
phase segments.

Expected outputs:

- `traj_L1_to_L2_periodic_orbits.html`
- `diagnostics_L1_to_L2_periodic_orbits.html`

## 32: Perturbed inertial recapture

[32_high_fidelity_recapture.py](https://github.com/GHevia/octavian/blob/dev/examples/composable/cislunar/32_high_fidelity_recapture.py)

This example samples the BSP Moon throughout the nominal arc and embeds the
CR3BP solution in its three-dimensional rotating/pulsating geometry. The
resulting inertial history seeds a second mission under Earth J2, ephemeris
Moon/Sun gravity, and cannonball SRP. The correction is reported as model
mismatch; the example does not claim that the ephemeris trajectory is
mathematically periodic.

Expected outputs:

- `traj_high_fidelity_cislunar_recapture.html`
- `diagnostics_high_fidelity_cislunar_recapture.html`

## 33: Jacobi-targeted periodic orbit

[33_jacobi_targeted_periodic_orbit.py](https://github.com/GHevia/octavian/blob/dev/examples/composable/cislunar/33_jacobi_targeted_periodic_orbit.py)

This example selects an L1 planar Lyapunov family member by canonical Jacobi
constant instead of fixing its initial x coordinate. Direct ASSET front/back
periodicity closes the orbit, a symmetry-plane component constraint fixes
phase, and `constraints.jacobi_constant(..., dimensional=False)` leaves the
initial state and period free to move to the requested invariant.

Expected outputs:

- `traj_jacobi_targeted_L1_periodic_orbit.html`
- `diagnostics_jacobi_targeted_L1_periodic_orbit.html`

## 34: Jacobi-targeted L1 family

[34_jacobi_targeted_periodic_orbit_family.py](https://github.com/GHevia/octavian/blob/dev/examples/composable/cislunar/34_jacobi_targeted_periodic_orbit_family.py)

This continuation example traces neighboring planar L1 Lyapunov orbits. Each
target uses the preceding solved history through `guesses.trajectory(...)`,
retains the `y=0` phase condition, and keeps the period in a narrow local
interval. This combination avoids the failed-target and family-switching modes
that arise from a broad-period solve with only endpoint seed states.

Expected outputs:

- `traj_L1_periodic_orbit_family.html`
- `traj_L1_periodic_orbit_family.png` (synodic XY projection)

For the canonical/SI boundary, periodicity formulation, transfer topology,
and current model limits, read
[Designing In The Cislunar Regime](cislunar.md).
