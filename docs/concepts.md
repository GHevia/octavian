# Concepts

Consider the [chemical transfer](examples/chemical.md). The engine fires,
the spacecraft coasts, and the engine fires again. Each interval is a
**phase**. The **mission** collects the phases, the conditions they must
satisfy and the cost the optimizer should minimize.

Read the sections below in that order, or jump to [choosing dynamics](#dynamics-and-perturbations)
or [interpreting the result](#solution). The [mission patterns](tutorials/mission-patterns.md)
show how the pieces fit together in Python.

## Mission

A [`Mission`](api.md#octavian.mission.Mission) is the top-level problem definition. It owns phases, objectives,
solver options, and seed-search settings. Calling [`mission.solve()`](api.md#octavian.mission.Mission.solve) validates
the mission, selects the backend, builds solver-compatible structures, and
returns a [`Solution`](api.md#octavian.results.solution.Solution).

## Phase

A [`Phase`](api.md#octavian.phase.Phase) describes one segment of flight. For example, the
[three-burn rendezvous](examples/waypoint.md) uses three coasting phases.
The impulses occur at their boundaries.

**A starting guess and a requirement have different jobs.** A phase's
`initial_state` and `final_state` help construct a starting trajectory.
Use [constraints](constraints.md) to specify which parts of those states
the solver must match. The start of a phase is called `Front`, and the
end is called `Back`. A `Path` condition applies along the arc.

Common phase inputs:

- `mode`: the phase type, such as `coast`, `finite_thrust`, or the compatible
  chemical-specific spelling `chemical_burn`.
- `spacecraft`: mass and thruster configuration.
- `dynamics`: gravity and perturbation configuration.
- `tof_bounds_s`: bounds on the phase end time, or on the duration when `tof_is_relative=True`.
- `constraints`: fixed states, path constraints, or terminal orbital elements.
- `variables`: decision variables such as impulsive delta-v.
- `previous` and `link`: phase ordering and boundary semantics.

## Constraints

[Constraints](api.md#octavian.constraints) describe the allowed trajectories. The following conditions are common.

- Full Cartesian boundary states.
- Minimum-radius path constraints.
- Terminal semi-major axis.
- Terminal eccentricity.
- Terminal inclination.
- Offset spherical keep-out zones.
- One-sided approach cones.
- Fixed-direction lighting-angle bounds.

## Variables

A variable gives the optimizer a choice. For example,
[`ImpulsiveDeltaV`](api.md#octavian.variables.ImpulsiveDeltaV) allows a velocity jump
at a phase boundary. The total Δv objective includes the magnitude of that jump.

## Links

Links define what happens at a phase boundary.

[`links.continuous()`](api.md#octavian.links.continuous) keeps position, velocity, and time continuous.

[`links.impulsive()`](api.md#octavian.links.impulsive) keeps position and time continuous while allowing velocity
to jump. That jump becomes an impulsive maneuver when an appropriate
`ImpulsiveDeltaV` variable is declared.

## Objectives

[Objectives](api.md#octavian.objectives) rank feasible trajectories. Use total delta-v for declared
impulsive maneuvers, propellant for finite-thrust phases, and total time for
time-of-flight trade studies. Propellant is evaluated once at the final
powered mass state, so a burn-coast-burn chain is not double-counted.

## Dynamics and perturbations

`Dynamics` configures the gravitational parameter, central-body radius, J2
coefficient, reference frame, characteristic scaling, and perturbation flags.
J2, Moon/Sun gravity, exponential cannonball drag, and cannonball solar
radiation pressure are implemented in the composable ASSET backend for coast
and finite-thrust phases. Moon, Sun, and SRP use the bundled reduced DE440
ephemeris in the `ECI_TOD` frame and require a mission initial epoch so
Octavian can build ASSET interpolation tables over the mission time bounds.
SRP's Sun table is an ephemeris dependency, not an implicit request for solar
third-body gravity.

For multi-phase missions, ephemeris coverage uses the latest cumulative
absolute Back-time upper bound. `Dynamics.third_body_table_margin_s` extends
the table beyond that bound so optimizer trial points and diagnostics remain
inside the interpolation interval even when phase inputs use
`tof_is_relative=True`.

Built-in `EARTH`, `MOON`, and `SUN` definitions keep gravity, radius, J2, and
frame origin consistent. Use `Dynamics.for_body(SUN)` for composable missions
or pass `central_body=SUN` to the quick transfer builder. Raw gravitational
parameters remain supported for custom bodies and backward compatibility.

Sun-centered support currently means idealized heliocentric two-body dynamics.
It does not yet generate planetary ephemeris states or model sphere-of-influence
departure and arrival transitions.

### Powered phases

`mode="finite_thrust"` selects the propulsion-neutral powered equations of
motion: Cartesian position and velocity, spacecraft mass, and a three-component
vector throttle. Its norm is bounded by one, and mass flow follows the selected
thruster's thrust and specific impulse. `mode="chemical_burn"` remains a fully
supported compatibility spelling and is reported as a chemical burn.

Powered phases can be used alone or in arbitrary powered/coast sequences. Coast
phases between the first and last powered phases automatically carry the mass
state so continuous links conserve spacecraft mass. A chain uses one spacecraft
configuration, but each powered phase may select a named thruster with
`phase.info["thruster"]`.

Use `objectives.minimize_propellant()` to maximize the final mass of the chain.
The generic `powered_phases` result table reports mass use for every powered
mode; the older `chemical_burns` key remains available for chemical phases.

`mode="low_thrust"` uses the same physical ODE and identifies the phase for
low-thrust-specific seed construction and reporting. The built-in
`guesses.low_thrust_spiral(...)` seed integrates constant-throttle tangential
steering with mass depletion, then releases every control sample and phase time
to the optimizer. Its `auto` direction raises or lowers based on the final
Cartesian seed anchor's radius.

The spiral seed is intended for near-circular, approximately coplanar orbit
raising or lowering. It is not an analytical solution and does not constrain
the optimized steering law. Use terminal orbital-element constraints so final
orbital phase remains free. Highly eccentric transfers, large plane changes,
and interplanetary arcs may need a different guess. For a change in
orbital plane, see the [Q-law example](tutorials/thrust-control.md#low-thrust-q-law-guesses-and-firing-plots).

### Relative motion

Relative states use the chief's RIC/RTN/LVLH axes: R is radial, I is in-track,
and C is cross-track. Two dynamics levels are deliberately separate:

- `Dynamics.cwh(...)` is the unforced, linear Clohessy-Wiltshire model for a
  circular chief and small separation. It is useful for quick studies and fast
  initial guesses. Adding perturbations to it is rejected.
- `Dynamics.relative(chief_initial_state_eci=...)` selects nonlinear or
  relative-element propagation. Its `propagation_mode` makes the native solver
  state explicit:

  - `"coupled_eci"` (default) propagates independent chief and deputy absolute
    Cartesian states. It supports central gravity, J2, Moon/Sun gravity,
    exponential drag, and SRP.
  - `"coupled_ric"` propagates the chief ECI state stacked with the deputy RIC
    state. It retains exact nonlinear central gravity for circular or
    eccentric chiefs.
  - `"nonlinear_ric"` propagates the exact six-state circular-chief equations
    before linearization. Linearizing this model produces CWH.
  - `"damico"` propagates `[δa, δλ, δex, δey, δix, δiy]` directly.
  - `"classical_elements"` propagates `[Δa, Δe, Δi, ΔΩ, Δω, ΔM]` directly.

  The non-default RIC and element formulations are currently two-body models.
  Select `"coupled_eci"` when perturbations are required. Regardless of native
  state, results and plots expose an RIC trajectory, and reconstructable
  absolute histories remain available as `solution.chief_trajectory_eci` and
  `solution.deputy_trajectory_eci`.

For analysis propagation, start with the consolidated namespace:

```python
from octavian import propagate
```

It exposes `inertial`, `two_body`, `cwh`, `nonlinear_ric`, `relative`,
`relative_elements`, and `cr3bp` without hiding the selected dynamics model.
`inertial` integrates Cartesian states directly with optional perturbations,
including circular and equatorial orbits. `two_body` provides the analytical
elliptic helper. State-history arrays use `[state, time]` columns. Coupled relative and
relative-element calls return result objects so their absolute, RIC, and native
representations remain available together.

`octavian.relative` retains the specialized functions and includes explicit
single-state and vectorized history transforms:

- `absolute_to_relative_state(...)` and `relative_to_absolute_state(...)`;
- `absolute_to_relative_history(...)` and `relative_to_absolute_history(...)`;
- `ric_basis(...)` and the compatibility name `lvlh_basis(...)`.
- absolute Cartesian, RIC, D'Amico ROE, and classical relative-element
  conversions in `octavian.relative.elements`;
- `propagate_relative_element_history(...)` for paired native and RIC output
  from one analytical or numerical propagation;
- `propagate_relative_orbital_elements(...)` and
  `propagate_relative_elements_to_ric(...)` as compatibility helpers when only
  one representation is needed;
- `propagate_nonlinear_relative_ric(...)` for the exact circular-chief RIC
  equations.

The transforms include the RIC angular-rate term in velocity. When chief
acceleration is supplied, they also include orbit-plane rotation from
cross-track acceleration. Rotating an ECI velocity difference by the position
direction-cosine matrix alone is not a valid relative velocity.

For analysis that should propagate the chief rather than prescribe it,
`propagate_relative_numerical(...)` advances absolute chief and deputy states
together with central gravity, J2, lunar/solar gravity, drag, and SRP. Its
result contains both absolute histories and the converted RIC history. It uses
a fixed-step fourth-order Runge-Kutta integrator, so `max_step_s` is an
explicit accuracy/cost choice rather than a hidden tolerance.

Passing `perturbations=` to `propagate_relative_orbital_elements(...)` or
`propagate_relative_elements_to_ric(...)` selects this same coupled numerical
path. Octavian converts the initial relative elements to an absolute deputy
state, propagates both vehicles, and reconstructs osculating D'Amico or
classical relative elements. The requested times must be monotonic with zero
at either endpoint, so both pre-event and post-event coast histories are
supported.

Relative phases may be composed into an ordered `previous=` chain. Continuous
links preserve the formulation's native state and time; mass is also preserved
through coasts between powered phases. All phases in a chain use the same
relative formulation and chief reference. Mixing inertial and relative phases
still requires an explicit frame-link model and is therefore rejected.

`relative_hop(...)` packages a departure coast and two-impulse transfer for the
quick API. `relative_transfer_chain(...)` repeats that pattern across ordered
RIC targets and inserts a bounded post-arrival coast between transfers. Both
return normal `Mission` objects, so their phases remain inspectable and
editable. In composable missions, `tof_is_relative=True` applies the declared
lower and upper bounds to that phase's duration rather than cumulative mission
time.

Finite-thrust relative phases use `propagation_mode="coupled_eci"`. The chief
remains unpowered while the deputy receives the ECI vector-throttle
acceleration and loses mass. Gravity and configured perturbations are evaluated
independently at both spacecraft; drag and SRP use their individual cannonball
properties and instantaneous deputy mass. A `relative_coast` between powered
phases propagates the same coupled state with constant deputy mass. Native RIC
and relative-element formulations remain propulsion-free; CWH can still supply
fast initial guesses without becoming the optimized dynamics.

`constraints.ric_state(...)` targets one native RIC component. Use it with CWH,
`"nonlinear_ric"`, or `"coupled_ric"` so no absolute-coordinate expression is
introduced. `constraints.relative_orbital_elements(...)` fixes a six-element
boundary and `constraints.relative_orbital_element(...)` targets one D'Amico or
classical relative element. A Back target combined with `tof_bounds_s` leaves
arrival time free; the target is applied directly to the propagated element
state. `solution.traj` remains an RIC view for plotting, while
`solution.native_relative_trajectory` exposes the stitched solver states when
all phase layouts have compatible widths, and
`solution.native_relative_phase_trajectories` always exposes one native array
per phase. `solution.relative_propagation_mode` identifies their formulation.

Relative geometry constraints operate on Cartesian position in the phase
frame. `keep_out_sphere` accepts an arbitrary center, `approach_cone` defines a
forward axis and half-angle, and `lighting_angle` bounds the angle to a fixed
direction. `solar_phase_angle` instead samples the Sun from the bundled SPICE
BSP at `Mission.initial_epoch`, subtracts the chief position, and rotates the
line into RIC throughout the arc. It requires `chief_initial_state_eci` so the
rotation is defined. Neither lighting constraint is an eclipse or power model.

### Cislunar CR3BP

`Dynamics.cr3bp(...)` uses a barycentric frame that rotates with a circular
primary-secondary pair. The default keeps public composable states and times
in SI while applying natural solver scaling. Set `dimensional=False` to solve
the actual equations with canonical distance, velocity, and time variables and
receive the trajectory in those same units.

The model is intentionally distinct from an inertial third-body perturbation.
Both primaries define the baseline equations, and neither follows a SPICE
ephemeris. Extra perturbations and mixed inertial/synodic phase links are
rejected in this initial implementation.

`octavian.cislunar` provides:

- dimensional/canonical state and time conversion;
- barycentric synodic conversion to and from barycenter-, primary-, or
  secondary-centered inertial states, including an optional inclined epoch
  basis;
- all five Lagrange points;
- deterministic forward or backward RK4 propagation;
- dimensional or canonical Jacobi constants;
- direct front, back, or path constraints on the Jacobi constant;
- a cubic Hermite seed used by composable CR3BP collocation phases.

The rotating-frame trajectory plot gives each primary and requested Lagrange
point its own legend item. Diagnostics report synodic state, range to each
primary, speed, and Jacobi conservation.

## Frames, layouts, and scaling

Every `Dynamics` declaration carries a `CoordinateFrame`. Inertial Earth missions
default to Earth-centered inertial coordinates. Solver results preserve that
metadata through `solution.frame`, so trajectory consumers do not have to infer
an origin or orientation from array shape.

The compiler uses named `StateLayout` objects for position, velocity, mass, and
controls. Public trajectories remain `[R, V, t]`, while powered phases can carry
mass and thrust controls without spreading raw column numbers through compiler
passes.

Public inputs and outputs use SI by default. [Canonical CR3BP](tutorials/cislunar-cr3bp.md#dimensional-and-canonical-states) is an explicit exception. `SolverScaling` only declares the
characteristic units used to condition the optimization problem. Automatic
endpoint-derived scaling remains the default, and the selected units are
available through `solution.scaling`.

## Spacecraft and thrusters

`Spacecraft` and `Thruster` hold mass and propulsion configuration. Impulsive
examples only need a lightweight thruster placeholder. Finite-burn examples
use thrust, specific impulse, and propellant mass to propagate mass depletion.
`Spacecraft.cannonball` holds constant projected drag/SRP areas and their
coefficients. Keeping these properties on each spacecraft lets exact relative
dynamics model differential ballistic behavior without mixing vehicle
geometry into environment flags.

## Solution

`Solution` wraps the backend result and attempt logs. A converged result can
report:

- final time,
- total delta-v,
- maneuver list,
- trajectory samples,
- phase segments,
- chemical burn summaries,
- constraint reports.
- reference-frame and solver-scaling metadata.
- dynamics-model metadata for relative trajectories.

ASSET's final `CONVERGED` or `ACCEPTABLE` status sets `solution.ok` and
`solution.feasible` to true. Only a fully converged optimization sets
`solution.optimality_converged` to true. A feasibility recovery can return
a usable trajectory without establishing optimality.

Octavian emits a `RuntimeWarning` when an accepted trajectory misses a
post-solve check or lacks converged optimality. These warnings appear in
`solution.summary()` and `solution.result.info["warnings"]`. They do not
trigger retries or `raise_on_fail`. Review `info["constraint_report"]`
for the actual values and residuals. To require every reported constraint
to pass, check `solution.result.info["reported_constraints_satisfied"]`.

Plotly helpers turn the trajectory and maneuvers into inspectable HTML files.
`save_relative_trajectory_html(...)` labels R, I, and C explicitly, places the
chief at the origin, and can draw a chief or keep-out radius.
`solution.viz().save_html(...)` selects that view automatically when the result
frame is relative. `solution.viz().save_diagnostics_html(...)` writes shared
time-axis state and geometry panels. Relative diagnostics include RIC state,
range, speed, and solar phase angle when ephemeris geometry is present;
inertial diagnostics include Cartesian state, radius, speed, and osculating
elements.

The Matplotlib backend provides the same inertial, relative, CR3BP, and
diagnostic views as ordinary figures. Import `save_trajectory_image`,
`save_relative_trajectory_image`, or `save_cr3bp_trajectory_image` from
`octavian.viz.matplotlib` and pass the trajectory and optional maneuvers, just
as with the HTML functions. `save_trajectory_diagnostics_image` writes state
and geometry panels. These functions save PNG or JPEG files; the matching
`show_*` functions open the active GUI backend. Use the corresponding
`*_figure` builder to customize labels, camera angles, or styling before export. Spatial figures default to 3D; pass
`projection="xy"`, `"xz"`, or `"yz"` to render an equal-scale 2D plane with
labels appropriate to the solution frame.

## Documentation for contributors {#documentation-contract}

When changing how a mission is configured, solved or inspected, update
the tutorial, example guide and API docstrings in the same pull request.
See the [developer architecture guide](developer-architecture.md) for the
path from a mission declaration to a result.
