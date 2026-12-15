# Developer Architecture

This page is for contributors who need to understand where functionality lives
and how the pieces fit together. Octavian is organized around four layers:

1. Configuration: user intent and problem setup.
2. Compilation: translation into solver-compatible ASSET objects.
3. Solving: optimization execution, retries, and backend dispatch.
4. Reporting: results, summaries, persistence, and visualization.

The public API should stay Python-first: mission scripts describe what the user
wants, while backend modules decide how that intent is compiled and solved.

## Where to start

Follow one of these paths from a public call to its regression test. All paths
in the table are relative to `octavian/`. Start with the module that owns the
decision you want to change.

| Task | Entry point | Implementation | First test under `tests/` |
| --- | --- | --- | --- |
| Change an impulsive transfer | `quick.py`, `conops.py` | `solvers/rendezvous_adapter.py` and `solvers/preconfigured.py` | `test_rendezvous_adapter.py`, `test_precoast_bounds.py` |
| Add a Python constraint | `constraints/__init__.py` | The matching family in `constraints/` | `test_constraint_dispatch.py` and the family tests |
| Support a file declaration | `config/io.py` | `config/builder.py`, `config/declarations.py`, `config/environment.py` | `test_config_loader.py`, `test_config_solver.py` |
| Change a seed | `guesses.py` | `solvers/compiler/initial_guesses.py` and its model-specific builders | `test_guesses.py`, `test_qlaw_guess.py` |
| Add a force | `models.py`, `forces.py` | `dynamics.py`, `relative/dynamics.py`, `solvers/compiler/phase_dynamics.py` | `test_cannonball_forces.py` |
| Change propagation | `propagate.py` | `astro/`, `relative/` or `cislunar/` | `test_propagation_api.py` and model tests |
| Change a solver attempt | `mission.py`, `runner.py` | `_asset.py` | `test_runner.py`, `test_asset_retry.py` |
| Expose a solved quantity | `solution.py` | `solvers/compiler/result_extraction.py`, `result.py` | `test_relative_solver.py`, `test_low_thrust_solver.py` |
| Add a plot or export | `Solution.viz()`, `Solution.to_ephemeris()` | `viz/solution.py`, `viz/diagnostics.py`, `exports/ephemeris.py` | `test_matplotlib_viz.py`, `test_ephemeris_exports.py` |

For a complete example, trace `examples/quick/01_two_impulse_free_time.py`
through `Mission.solve()`. Then add `constraints.min_radius(6_500_000)`
to the rendezvous phase and follow the change in backend. The endpoints and
impulses stay the same. The second solve also applies the radius bound.

## Object Model

Octavian uses inheritance only where the relationship is truly "is-a".
Composition is preferred for "has-a" relationships and user-facing mission
assembly.

### Is-A Relationships

- `Constraint` is the abstract base class for all constraint declarations.
- `OrbitalElementConstraint` is a `Constraint` that targets an orbital element.
- `SemiMajorAxis`, `Eccentricity`, `InclinationDeg`, `MinRadius`, `State`, and
  `Position` are specific constraint declarations.

These classes share the same conceptual contract: each object describes a
solver requirement, exposes a canonical `value`, and implements
`apply(asset_phase, context)`. The concrete method contains the ASSET formula,
so a contributor can understand `StateComponent`, `SemiMajorAxis`, or another
constraint without finding a matching type branch in the compiler.

### Constraint Dispatch

The composable compiler creates one lightweight `ConstraintContext` per phase
and passes it to every declaration's `apply` method. The context supplies the
state layout, dynamics model, vector-function namespace, relative-state
expressions, and ephemeris tables needed by the formula. Constraint objects
remain immutable and do not retain ASSET phases or context between solves.

New constraint types therefore do not need registration in a central
`isinstance` chain. A concrete subclass implements `value` and `apply`; optional
solved-value diagnostics can override `report(context)`.

### Has-A Relationships

- `Mission` has phases, spacecraft, objectives, solver options, a run plan, a
  retry policy, and a solve configuration.
- `Phase` has spacecraft, dynamics, constraints, variables, events, a previous
  phase, and an optional link.
- `Dynamics` has perturbation flags and physical constants.
- `Spacecraft` has thrusters and mass properties.
- `Solution` has a backend result and attempt logs.
- `RendezvousResult` has trajectory samples, maneuver markers, objective
  metadata, and backend-specific info.

These are composition relationships. For example, a phase is not a spacecraft
and is not dynamics; it owns references to those objects because they are part
of the phase definition.

## File Map

### User-Facing Configuration

- `octavian/mission.py`: top-level `Mission` container and `Mission.solve()`.
- `octavian/phase.py`: `Phase` definitions and boundary-state helper.
- `octavian/models.py`: `Dynamics`, `Perturbations`, solve config, run plans,
  stages, and retry policy.
- `octavian/spacecraft.py`: spacecraft and thruster data models.
- `octavian/forces.py`: validated cannonball properties, exponential
  atmospheres, and pure numerical drag/SRP accelerations shared by analysis and
  solver dynamics.
- `octavian/guesses.py`: typed user declarations for phase initial guesses.
- `octavian/constraints/` holds the public factories, declarations and their
  `apply` and `report` methods. `base.py` defines the protocols and shared
  validation. `cartesian.py`, `orbital.py`, `geometry.py`, `relative.py` and
  `cislunar.py` own their respective families. `reporting.py` builds common
  report rows. Re-export new public names in `__init__.py` so scripts can
  continue to use `from octavian import constraints`.
- `octavian/variables.py`: user-facing optimization variables such as
  `ImpulsiveDeltaV`.
- `octavian/events.py`: boundary events such as impulses.
- `octavian/links.py`: continuous and impulsive phase link declarations.
- `octavian/objectives.py`: objective declarations such as total delta-v,
  propellant, and final time.
- `octavian/conops.py`: reusable concept-of-operations mission builders.
- `octavian/quick.py`: high-level quick-start problem builders.
- `octavian/propagate.py`: compatibility-preserving analysis facade over
  two-body, relative, relative-element, and CR3BP propagators.
- `octavian/specs.py`: lower-level problem specifications used by legacy quick
  and rendezvous flows.

### Astrodynamics And Data

- `octavian/dynamics.py`: ASSET vector-function ODEs for inertial two-body, J2,
  third-body, cannonball drag/SRP, mass-coast, and propulsion-neutral
  finite-thrust dynamics.
- `octavian/astro/kepler.py`: Kepler propagation, orbital element conversion,
  and dense initial guesses.
- `octavian/astro/lambert.py`: Lambert seed generation and selection.
- `octavian/astro/types.py`: vector normalization helpers.
- `octavian/astro/units.py`: default unit scaling for ASSET phases.
- `octavian/relative/`: CWH, exact RIC, coupled chief/deputy, coupled relative
  finite-thrust, and native relative-element models; analytic/numerical
  propagation; seeding; and absolute/RIC/ROE transforms.
- `octavian/cislunar/`: CR3BP physical-system metadata, canonical and
  synodic/inertial transforms, deterministic propagation, Hermite collocation
  seeds, invariants, and the dimensional ASSET ODE.
- `octavian/time.py`: time-bound normalization.
- `octavian/data/ephemeris.py`: bundled reduced Sun/Moon ephemeris access,
  epoch conversion, and SPICE sampling.
- `octavian/data/parser.py`: developer utility for producing a reduced BSP from
  a larger source ephemeris. Runtime code should not depend on it.

### Solving And Compilation

- `octavian/runner.py`: validates missions, selects the backend, manages stages,
  and records retry attempts in `Solution`.
- `octavian/_asset.py`: ASSET import boundary, small compatibility helpers, and
  the shared protected solve wrapper.
- `octavian/solvers/options.py`: solver option dataclass shared by ASSET
  backends.
- `octavian/solvers/preconfigured.py` builds the fixed two-impulse free-time
  and precoast-transfer problems. Both backends use `octavian/solvers/precoast.py`
  to intersect departure times with the final-time and duration bounds before
  searching for a Lambert seed.
- `octavian/solvers/rendezvous.py`: compatibility shim for the old
  preconfigured backend import path.
- `octavian/solvers/composable.py`: stable composable-solver entry point and
  compilation orchestrator.
- `octavian/solvers/compiler/phase_compiler.py` prepares guess rows for the
  native layout and constructs an ASSET phase. See the solve flow below for
  the surrounding compiler passes.
- `octavian/solvers/compiler/powered_guessing.py`: pure numerical low-thrust
  spiral estimates and dynamics-integrated powered guess rows.
- `octavian/solvers/compiler/relative_constraint_compiler.py`: compatibility
  wrappers and relative-geometry constraint discovery used by guess selection.
- `octavian/solvers/compiler/relative_state_constraint_compiler.py`:
  compatibility wrappers and relative-state constraint discovery.
- `octavian/solvers/compiler/nonlinear_relative_compiler.py`: the boundary
  between each nonlinear native layout and public RIC constraints, objectives,
  solar geometry, absolute-history reconstruction, and result extraction.
- `octavian/coordinates/`: immutable frame, state-layout, and characteristic
  scaling declarations shared by configuration, compilation, and reporting.
- `octavian/bodies/`: immutable central-body constants and case-insensitive
  catalog lookup used by quick and composable dynamics configuration.
- `octavian/solvers/constraint_compiler.py`: compiler-owned application/report
  contexts, compatibility wrappers, constraint lookup, and terminal post-burn
  shell handling.
- `octavian/solvers/third_bodies.py`: shared ephemeris table construction and
  phase perturbation helpers used by third-body gravity and SRP. Ephemeris
  dependencies are kept separate from gravitational body selection.

### Reporting And Visualization

- `octavian/result.py` owns the shared `RendezvousResult`, summaries and
  persistence. The legacy solver modules continue to export this class.
- `octavian/solution.py` owns the user-facing wrapper and attempt log.
- `octavian/viz/solution.py` routes `solution.viz()` calls to the correct
  backend and frame. Plotting imports remain lazy.
- `octavian/types.py`: shared small result types such as `Maneuver`.
- `octavian/study.py`: study-level utilities.
- `octavian/viz/diagnostics.py`: plotting-backend-independent time-series data.
- `octavian/viz/plotly.py`: Plotly trajectory and diagnostic visualization.
- `octavian/viz/matplotlib.py`: static image and desktop trajectory visualization.
- `octavian/viz/data/`: bundled visualization assets.

## Mean Element Analysis

`octavian.propagate.mean_elements` exposes the secular propagator in
`octavian/astro/mean_elements.py`. It accepts a mean orbit and elapsed times
without compiling an ASSET problem. Only the conversions and
`MeanElementHistory.to_osculating()` evaluate short-period corrections.
The [propagation tutorial](tutorials/propagation.md#mean-elements-and-short-period-reconstruction)
defines the fields, units and validity limits.

### From acceleration to rates

`octavian/astro/equinoctial.py` holds the Cartesian conversions, Kepler solve
and Gauss matrix shared with the Q-law seed generator. Q-law uses **true
longitude** L. The mean model uses **mean longitude** λ. Both share the five
shape and orientation elements x = [p, f, g, h, k].

1. Sample λ uniformly over one unperturbed orbit and solve Kepler's equation
   for L at each point. Project the Cartesian J2 acceleration onto the
   radial, along-track and orbit-normal axes.
2. Multiply the Gauss matrix by those components to obtain the five J2
   rates of x. The normal acceleration also perturbs L directly.
3. Use the chain rule to map the perturbations of L, f and g into λ.
   With longitude of periapsis ϖ = atan2(g, f), λ = ϖ + M(e, L − ϖ).
   Near circularity, λ ≈ L − 2f sin L + 2g cos L. Differentiating this
   expression avoids division by eccentricity when ϖ is undefined.

### Separate drift from oscillation

For an unperturbed mean motion n, the time derivative of a Fourier mode
exp(i k λ) multiplies that mode by i k n. Divide the nonzero rate modes by
i k n to integrate them. The zero mode belongs to secular propagation.
Leaving the correction's zero coefficient at zero defines the averaging
convention and prevents double-counting drift.

Integrate x first. Since a = p/(1 − f² − g²) and n = √(μ/a³), a periodic
change in shape also perturbs mean motion. Differentiating n gives

```text
δn / n = −3 δp / (2p) − 3 (f δf + g δg) / (1 − f² − g²)
```

Add δn to the direct J2 longitude rate before integrating λ. Evaluate all
six series at the input mean longitude. The inverse solves
`mean = osculating − correction(mean)` by fixed-point iteration.

### Check the numerical implementation

At periapsis the maximum true-to-mean anomaly rate ratio is
√(1 + e) / (1 − e)^(3/2). The automatic grid uses at least 40 times this
ratio, limiting the estimated true-anomaly step to 9°. This is a sampling
heuristic. In `tests/test_mean_elements.py`, compare against a denser grid
to catch aliasing. Separately compare with Cartesian integration and halve
J2 to check that the first-order model's residual drops by approximately
a factor of four. Round trips alone only test that the two maps agree.

## Solve Flow

`Mission.solve()` creates a `MissionRunner`. The runner validates the phases,
selects a backend and records attempts. Both backends resolve the declared
costs with `objectives.resolve_objectives`. The first declaration of each kind
wins, including a weight of zero. An explicit time cost overrides `w_time`.

### Choosing a backend

`solvers/rendezvous_adapter.py` owns the translation between a mission and the
two fixed transfer specs. A simple central-gravity rendezvous can use
`solvers/preconfigured.py`. A constraint, explicit guess, decision variable,
powered mode, alternate model or active perturbation requires the composable
compiler. Check `Dynamics.active_perturbations()` when debugging force selection.
An explicit `Perturbations()` overrides convenience flags.

Quick rendezvous builders promise two endpoint states and a maneuver pattern.
When a path constraint or force needs the composable solver, `as_composable`
makes those promises explicit on phase copies. A manually configured phase
with boundary declarations or decision variables retains its own semantics.
Its `initial_state` and `final_state` are seed anchors. Use a state or position
constraint for a required boundary value.

### Compiling a mission

Read `solvers/composable.py` for the execution order. The following files live
under `solvers/compiler/`.

| Pass | Owner | What leaves the pass |
| --- | --- | --- |
| Validate and resolve inputs | `mission_context.py` | One `MissionContext` with absolute time bounds, units, force tables, objective weights and phase classifications |
| Select seeds | `initial_guesses.py` | `PhaseGuesses` with rows and diagnostics keyed by phase index |
| Construct phases | `phase_assembly.py` and `phase_compiler.py` | Ordered `PhaseBuild` records with declarations, native layouts, ODEs and ASSET phases |
| Apply settings and constraints | `problem_setup.py` | Scaled phases with mesh settings, bounds, controls and user constraints |
| Connect phases and apply costs | `phase_links.py`, `objective_compiler.py` | Continuity equations and costs at links and mission boundaries |
| Read solved histories | `result_extraction.py` | A `RendezvousResult` with public trajectories, physical controls, maneuvers and diagnostics |

`phase_models.py` maps the phase declaration to a native layout.
`phase_dynamics.py` selects its equations of motion. When a model adds a state,
check both modules, the named groups in `coordinates/layouts.py`, and the
reported history. Public Cartesian rows are `[R, V, t]`. A native row can also
include mass, attitude, chief states or controls. Use `layout.time_column` and
named groups for native rows.

`initial_guesses.py` dispatches to `inertial_guessing.py`, `relative_guessing.py`,
`cr3bp_guessing.py` or `burn_guessing.py`. The latter calls the spiral and
Q-law implementations in `powered_guessing.py` and `qlaw_guessing.py`.
A complete explicit history bypasses numerical seed searches. Its sample
count is independent of the requested mesh. Temporary inherited mass and
attitude guesses stay on a copy during phase assembly.

### Solver status and recovery

Both backends call `_asset.solve_with_standard_sequence()`. It calls
`solve()` and `optimize()`, saves a snapshot of the optimization iterate,
and runs a recovery `solve()` if optimization did not converge. The final
flag determines feasibility. Only a converged optimization establishes
optimality. Composable results also check every reported constraint. Inspect
`solution.result.info["solve_report"]` to distinguish these outcomes.

If ASSET reports non-monotonic mesh times, the wrapper retries with adaptive
mesh disabled on the problem and all compiled phases. A repeated failure
raises `AssetNonMonotonicTimeError`. Other exceptions pass to the runner.
The runner's mission-level attempt log is separate from these backend stages.

### Adding a constraint

1. Put the dataclass, factory, formula and optional solved-value report in
   the matching family module. Keep ASSET objects in the supplied context.
2. Export the class and factory from `constraints/__init__.py`. The compiler
   already calls the declaration's `apply` method.
3. Test the factory, the formula and one end-to-end mission. Include a case
   that fails when the solver ignores the declaration.
4. If configuration files should accept the declaration, add the parser and
   unknown-field checks in `config/declarations.py`. Update the corresponding
   tutorial and example.

## Contributor Rules Of Thumb

- Use inheritance for shared contracts and true subtype relationships.
- Use composition for mission assembly and solver configuration.
- Do not retain ASSET objects on user intent declarations; receive transient
  solver objects through compiler-owned contexts during `apply`.
- Keep ASSET-specific code behind `_asset.py` or solver modules.
- Prefer small dataclasses with explicit names over dictionaries when the
  structure is part of the API.
- Do not make a helper public until more than one module needs the same concept.
- Update examples and docs in the same PR as user-facing behavior changes.

## Robustness Campaigns

Solver robustness tests live under `tests/robustness`. The orbit-transfer
campaign generates valid elliptic endpoint orbits from a fixed master seed and
stores a separate seed for every case. This makes any optimizer failure
reproducible without relying on global NumPy random state.

The regular solver suite runs a small representative sample. Every fifth
scenario transfers between low orbit and an endpoint at least 500 km above
GEO. Raising and lowering cases exercise both quick and composable backends
across direct, continuous-link, and impulsive-link layouts. Run the larger
campaign sequentially in the Octavian development environment with:

```powershell
conda run -n octavian-dev python tests/robustness/run_orbit_transfer_campaign.py --cases 100
```

The runner writes a JSON report containing every scenario, selected API knobs,
runtime, result metrics, and exception details. To expand the pytest sample
without using the report runner, set `OCTAVIAN_ROBUSTNESS_CASES` before invoking
pytest. Keep the master seed fixed for release qualification; use a different
seed for exploratory campaigns and preserve any failing case seed as a
regression test.
