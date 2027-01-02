# Developer Architecture

Follow a mission from the Python objects you declare to the numerical
problem ASSET solves. For the public interface, start with [mission concepts](concepts.md).
For a source walkthrough, use a [developer checkout](tutorials/development-environment.md).

Start at [`solve_resolved_mission`](https://github.com/GHevia/octavian/blob/dev/octavian/solvers/composable.py). Its four
calls select a guess, compile the mission, run ASSET and extract the result.
Open [the mission compiler](https://github.com/GHevia/octavian/blob/dev/octavian/compiler/mission.py) next. The function `compile_mission` shows the
order in which Octavian creates phases, configures ASSET, installs constraints,
links phases and applies objectives. Stop there to inspect the problem before
the optimizer runs. Paths below are relative to `octavian/` unless specified.

## Follow a solve from an example

Open [08 chemical burn j2](https://github.com/GHevia/octavian/blob/dev/examples/composable/earth_centered/08_chemical_burn_j2.py). This example
has a departure burn, a coast and an arrival burn. Follow the final state
constraint, the gravity field and the propellant objective through the same solve.

1. `mission.py` passes `Mission.solve()` to `MissionRunner.solve()` in
   `solvers/runner.py`. The runner resolves the mission once and reuses the
   validated phases across stages and retries. Each attempt builds fresh
   ASSET objects in `solvers/composable.py` and the compiler.
2. `compiler/resolution.py` runs `resolve_mission()`. Each `ResolvedPhase`
   records the predecessor index, time bounds, dynamics model and native
   state layout. `compiler/guesses/initial_guesses.py` chooses the initial histories.
3. `compiler/mission.py` calls `build_phases()` in `compiler/phase.py` and creates
   one `oc.OptimalControlProblem()`. Each `CompiledPhase` holds the resolved
   inputs, its ODE and the ASSET phase produced by `ode.phase(...)`.
4. The compiler attaches the equations and costs described below.
   `solvers/asset.py` runs the completed problem. `results/extraction.py` reads
   the final iterate. The runner returns a `Solution` containing the result and
   attempt log.

### Where is the constraint applied?

The arrival burn passes `constraints.state(target_state, where="Back")`.
The factory in `constraints/cartesian.py` returns a `State` declaration.
The phase's `final_state` field supplies a guess. The `State` constraint
enforces the requested endpoint.

Follow `compile_mission` → `compiler/problem_setup.py` (`apply_phase_constraints`)
→ `compiler/constraints.py` (`apply_constraints`) → `State.apply` in
`constraints/cartesian.py`. That last method calls `phase.addBoundaryValue`
with the position and velocity groups for this burn. For a path constraint
such as `constraints.min_radius(6_500_000)`, the same loop reaches
`MinRadius.apply` in `constraints/geometry.py` and adds a lower norm bound.

`compiler/boundaries.py` resolves how each endpoint treats velocity. At a
departure or arrival impulse, the specified velocity becomes a reference
for the maneuver cost. `State.apply` keeps position and any time equality.
At an impulsive link, `compiler/linking.py` lets velocity jump between phases.
An explicitly specified outgoing velocity still binds the new phase.
`objectives/delta_v.py` and `results/extraction.py` use the same resolved
boundaries to charge and report each maneuver.

### Where are the dynamics set?

The example passes `Dynamics(perturbations=Perturbations(spherical_harmonics=gravity))`
to each phase. `models.py` defines these settings. `resolve_phase` calls
`model_for_phase` in `dynamics/selection.py`. For this mission,
`CartesianDynamics` in `dynamics/inertial.py` validates the settings and
selects a layout from `dynamics/controls.py`. During `compile_phase`, its `build_ode`
method creates `FiniteThrustECI` for each burn and `MassCoastECI` for the coast.
The coast carries the mass state between burns. Both equations live in
`dynamics/cartesian.py` and use force expressions in `dynamics/forces/`.
`compiler/linking.py` adds continuity equations to the problem.

### Where is the objective set?

The example calls `objectives.minimize_propellant(weight=0.0)`. Zero is
intentional here. The example checks feasibility and reports propellant use.
Set a positive weight to optimize propellant consumption. In
`objectives/__init__.py`, `resolve_objectives` resolves defaults and legacy
`Objective(kind=...)` values. Unknown or duplicate kinds raise an error.

After linking, `compile_mission` calls `objective.apply(problem, context)`
for each cost. `MinimizePropellant.apply` in `objectives/propellant.py`
uses `addValueObjective` on the final powered phase's mass column. The
negative coefficient rewards higher final mass. `objectives/delta_v.py`
owns the boundary and link impulse costs. `objectives/time.py` owns final time.

### Where does ASSET actually run?

Set a breakpoint at `_run_sequence` in `solvers/asset.py`. In the same file,
`solve_problem` passes the compiled problem to `solve_with_standard_sequence`.
The sequence calls `ocp.solve()` and then `ocp.optimize()`. The wrapper saves the optimization iterate and can retry
feasibility after an unsuccessful optimization. Only a converged optimization
establishes optimality. Inspect `solution.result.info["solve_report"]` for
the individual ASSET stages and `solution.attempts` for mission-level retries.

If ASSET reports non-monotonic mesh times, the wrapper retries with adaptive
mesh disabled on the problem and all compiled phases. The diagnostic and
mesh switch live in `solvers/recovery.py`. The module `_asset.py` handles
backend imports and setup helpers. A repeated failure raises
`AssetNonMonotonicTimeError`. After the solve, `results/extraction.py` calls
the constraints' `report` methods and checks reported violations before
accepting convergence.

## Choosing an initial guess

Open [01 two impulse free time](https://github.com/GHevia/octavian/blob/dev/examples/quick/01_two_impulse_free_time.py). The call to
`two_burn_rendezvous` in `quick.py` delegates to `builders/rendezvous.py`.
Inspect `mission.phases` immediately. Both endpoint constraints and both
impulse variables are already present. A precoast adds a predecessor and an
impulsive link. The departure position and time stay grouped in ASSET because
changing the order of equalities can affect the local optimum.

`constraints/targets.py` merges repeated Cartesian targets at a boundary
and rejects incompatible values. This covers declarations passed to the
builder and constraints appended before solving. On an ordinary coast,
`initial_state` and `final_state` alone provide seed anchors. A compatibility
step in `compiler/boundaries.py` expands older bare transfer and rendezvous
declarations on copies. Direct legacy transfer specs enter through
`solvers/preconfigured.py`, which converts them into missions once.

`compiler/guesses/` contains inertial, relative, CR3BP, burn, spiral, Q-law
and precoast seed builders. A complete `guesses.trajectory(...)` history skips
the search. `rows.py` converts seed samples into the resolved layout. A dense
history's sample count is independent of the requested mesh.

## Object lifetimes and ownership

| Object | What it contains | Where to look |
| --- | --- | --- |
| `Mission` and `Phase` | User declarations, options, objectives, vehicle, dynamics, constraints and links | `mission.py`, `phase.py` |
| `ResolvedMission` and `ResolvedPhase` | Per-solve phase copies, absolute bounds, model selection, layouts, scaling and environment tables | `compiler/resolution.py` |
| `CompiledMission` and `CompiledPhase` | ASSET objects plus the resolved inputs for this solve | `compiler/mission.py`, `compiler/phase.py` |
| `Solution` and `RendezvousResult` | Attempt history, trajectories, diagnostics and maneuver records | `results/solution.py`, `results/result.py` |

`Mission.validate()` leaves Python declarations unchanged. Call
`mission.with_defaults()` to inspect inherited values. It copies phase objects
and their declaration lists, redirects predecessor references and resolves
named spacecraft. The vehicle and environment objects are shared. A subsequent
solve re-reads the original declarations. `Phase.inherit_defaults()` remains
an explicit in-place operation. File loaders return populated phase copies for
inspection.

A mission has phases. A phase has dynamics and a spacecraft. A constraint,
objective or dynamics model implements a behavior that the compiler calls.
For example, a powered phase selects a thruster from its spacecraft and
uses the same force functions as a coast. Adding drag does not require a
separate class for every combination of forces.

## Extend a mission

### Add an objective or dynamics model

This runnable example adds a weighted final-time cost and selects the expression implementation of two-body dynamics.
The cost uses the time column from the resolved layout. The model accepts
only the unperturbed, unpowered Cartesian configuration it implements.

```python
from octavian import Dynamics, Objective, SolverOptions, state, two_burn_rendezvous
from octavian.coordinates import CARTESIAN
from octavian.dynamics import DynamicsModel, TwoBodyECI


class ArrivalCost(Objective):
    def apply(self, problem, context):
        final = context.phases[-1]
        final.asset_phase.addValueObjective("Back", final.layout.time_column, self.weight)


class CoastModel(DynamicsModel):
    def validate(self, context):
        if context.perturbed or context.carries_mass:
            raise ValueError("CoastModel requires a simple two-body coast.")

    def state_layout(self, context):
        return CARTESIAN

    def build_ode(self, context):
        mu = context.phase.dynamics.mu_m3ps2
        return TwoBodyECI(mu_m3ps2=mu, backend="expression")


mission = two_burn_rendezvous(
    state([7e6, 0, 0], [0, 7500, 0]),
    state([0, 7e6, 0], [-7500, 0, 0]),
    solver_options=SolverOptions(asset_threads=(1, 1)),
)
mission.phases[0].dynamics = Dynamics(model=CoastModel())
mission.objectives = [ArrivalCost("arrival", weight=0.001)]
solution = mission.solve()
assert solution.ok
assert solution.result.info["dynamics_model"] == "CoastModel"
```

Choose a unique objective kind. Combine weights explicitly if two declarations
represent the same cost. A zero weight is honored. A custom objective
implements `apply` directly without registering with the compiler.

### Extend the state or controls

A dynamics model **has a layout**. Extend `DynamicsModel` when the equations
change. Reuse a model and supply a different vehicle, environment or control
configuration when its equations already describe the mission.

1. In `state_layout`, return a `StateLayout` with separate state and control
   names and groups. Indices in each group start at zero within its own vector.
   Native rows contain states, time, then controls. Keep Cartesian `position`
   and `velocity` groups for the standard trajectory view.
2. Put a quantity with a differential equation in the state. To carry it across
   phases, add a pair such as `("attitude", "Attitude")` to `linked_states`
   on both layouts and expose the matching ASSET group. A directly chosen
   command belongs in `control_groups`. The linker never imposes continuity
   on controls. An attitude state alone does not select Euler slew controls.
3. Implement `build_ode` with matching dimensions and variable groups.
   Override `asset_units` if the extra states need their own scales. Use a
   constraint's `apply` to set initial conditions or command bounds. Built-in
   thrust limits live in `compiler/controls.py`.
4. For a layout without an automatic seed, pass
   `guesses.trajectory(rows, time_column=layout.time_column)`. The compiler
   checks the ODE dimensions and row width before creating the ASSET phase.
   Inspect the native columns with `solution.trajectory_guess()`.

See `tests/test_dynamics_dispatch.py` for a working additional scalar state
and independent command. The built-in Euler model uses kinematic angles and
normalized slew rates. A new attitude equation, angle-command model or
coordinate frame still needs its own physics, and may need a seed strategy,
coordinate transforms or reporting conversions.

### Add a constraint

1. Put the declaration, factory, `apply` and optional `report` together in the
   appropriate family under `constraints/`. The contexts in `constraints/base.py`
   describe the inputs available during compilation and reporting.
2. Export public names from `constraints/__init__.py`. Keep solver objects
   local to `apply`. If a file format should accept the declaration, add a parser
   and unknown-field checks in `config/declarations.py`.
3. Test the factory, equations and a public solve. Include a case that would
   incorrectly pass if the compiler dropped the constraint.

## Where to start

| Change | Implementation | First tests under `tests/` |
| --- | --- | --- |
| Phase inheritance or copying | `mission.py`, `phase.py` | `test_mission_resolution.py` |
| Quick transfer or Lambert seed | `builders/rendezvous.py`, `compiler/guesses/inertial.py` | `test_transfer_inputs.py`, `test_precoast_bounds.py` |
| Constraint or cost | `constraints/`, `objectives/` | `test_rendezvous_boundaries.py`, `test_objective_dispatch.py` |
| Dynamics model or force | `dynamics/base.py`, `dynamics/forces/`, `forces.py`, `relative/dynamics.py` | `test_dynamics_dispatch.py`, `test_cannonball_forces.py` |
| Trajectory guess | `guesses.py`, `compiler/guesses/` | `test_guesses.py`, `test_qlaw_guess.py` |
| Configuration file | `config/io.py`, `config/builder.py`, `config/declarations.py`, `config/environment.py` | `test_config_loader.py`, `test_config_solver.py` |
| Propagation | `propagate.py`, `astro/`, `relative/`, `cislunar/` | `test_propagation_api.py` |
| Execution and recovery | `solvers/runner.py`, `solvers/asset.py`, `solvers/recovery.py` | `test_runner.py`, `test_asset_retry.py` |
| Result, plot or export | `results/extraction.py`, `viz/solution.py`, `exports/ephemeris.py` | `test_relative_solver.py`, `test_matplotlib_viz.py`, `test_ephemeris_exports.py` |

Existing mission scripts can keep their imports. `octavian.solution`,
`octavian.result` and `octavian.solvers.rendezvous` still export the original
public names. Internal compiler imports have moved from
`octavian.solvers.compiler` to `octavian.compiler`.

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

## Robustness Campaigns

Solver robustness tests live under `tests/robustness`. The orbit-transfer
campaign generates valid elliptic endpoint orbits from a fixed master seed and
stores a separate seed for every case. This makes any optimizer failure
reproducible without relying on global NumPy random state.

The regular solver suite runs a small representative sample. The campaign checks
both endpoint positions, both maneuvers and the trajectory time history. Every fifth
scenario transfers between low orbit and an endpoint at least 500 km above
GEO. Raising and lowering cases exercise both quick and composable inputs
across direct, continuous-link, and impulsive-link layouts. Run the larger
campaign sequentially in the Octavian development environment.

```powershell
conda run -n octavian-dev python tests/robustness/run_orbit_transfer_campaign.py --cases 100
```

The runner writes a JSON report containing every scenario, selected API knobs,
runtime, result metrics, and exception details. To expand the pytest sample
without using the report runner, set `OCTAVIAN_ROBUSTNESS_CASES` before invoking
pytest. Keep the master seed fixed for release qualification. Use a different
seed for exploratory campaigns and preserve any failing case seed as a
regression test.
