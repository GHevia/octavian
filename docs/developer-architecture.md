# Developer Architecture

Start at `octavian/compiler/mission.py`. The function `compile_mission` shows the
order in which Octavian creates phases, configures ASSET, installs constraints,
links phases and applies objectives. Stop there to inspect the problem before
the optimizer runs. Paths below are relative to `octavian/` unless specified.

## Follow a solve from an example

Open `examples/composable/earth_centered/08_chemical_burn_j2.py`. This example
has a departure burn, a coast and an arrival burn. Follow the final state
constraint, the gravity field and the propellant objective through the same solve.

1. `mission.py` passes `Mission.solve()` to `MissionRunner.solve()` in `runner.py`.
   The runner obtains a validated copy, chooses the seed strategy and handles
   stages and retries. This example goes through `solvers/composable.py`.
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
`Phase.has_impulse()` identifies where velocity can jump.

### Where are the dynamics set?

The example passes `Dynamics(perturbations=Perturbations(spherical_harmonics=gravity))`
to each phase. `models.py` defines these settings. `resolve_phase` calls
`model_for_phase` in `compiler/phase_dynamics.py`. The selected model validates
the settings and returns the layout. During `compile_phase`, its `build_ode`
method creates `FiniteThrustECI` for each burn and `MassCoastECI` for the coast.
The coast carries the mass state between burns. Both equations live in
`dynamics/cartesian.py` and use force expressions in `dynamics/forces.py`.
`compiler/linking.py` adds continuity equations to the problem.

### Where is the objective set?

The example calls `objectives.minimize_propellant(weight=0.0)`. Zero is
intentional here. The example checks feasibility and reports propellant use.
Set a positive weight to optimize propellant consumption. In
`objectives/__init__.py`, `resolve_objectives` resolves defaults and legacy
`Objective(kind=...)` values. Unknown kinds raise an error.

After linking, `compile_mission` calls `objective.apply(problem, context)`
for each cost. `MinimizePropellant.apply` in `objectives/propellant.py`
uses `addValueObjective` on the final powered phase's mass column. The
negative coefficient rewards higher final mass. `objectives/delta_v.py`
owns the boundary and link impulse costs. `objectives/time.py` owns final time.

### Where does ASSET actually run?

Set a breakpoint in `solvers/asset.py` at `solve_compiled_mission`. Step into
`_asset.py` at `solve_with_standard_sequence` to see the calls to `ocp.solve()`
and `ocp.optimize()`. The wrapper saves the optimization iterate and can retry
feasibility after an unsuccessful optimization. Only a converged optimization
establishes optimality. Inspect `solution.result.info["solve_report"]` for
the individual ASSET stages and `solution.attempts` for mission-level retries.

If ASSET reports non-monotonic mesh times, the wrapper retries with adaptive
mesh disabled on the problem and all compiled phases. A repeated failure raises
`AssetNonMonotonicTimeError`. After the solve, `results/extraction.py` calls
the constraints' `report` methods and checks reported violations before
accepting convergence.

## Choosing an initial guess

`examples/quick/01_two_impulse_free_time.py` starts with a convenience builder
in `quick.py` and `conops.py`. `solvers/rendezvous_adapter.py` checks whether
a direct or precoast transfer spec can preserve the requested settings.

- For a simple transfer, `solvers/preconfigured.py` builds the bounded Lambert
  seed and translates the spec into ordinary phases and costs. The adapter
  preserves the grouping of departure position and time. Changing the order
  of equalities can lead ASSET to a different local optimum.
- With a path constraint, custom objective or perturbation, `expand_rendezvous`
  makes the implicit endpoints and impulses explicit on copies. Hand-built
  phases with explicit boundary declarations keep their own constraints.
- Both paths use `resolve_mission`, `compile_mission` and `solve_compiled_mission`.
  The direct spec entry points remain available for existing callers.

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

Choose a unique objective kind. The first declaration of each kind wins,
including a zero weight. A custom class implements `apply` directly. It needs
no change to the compiler's objective loop. Use a layout already supported by
the guess, linking and reporting code. A new coordinate representation can
also require new transformations and unit choices. The compiler checks ODE
state and control dimensions before constructing the ASSET phase.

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
| Quick transfer or Lambert seed | `solvers/rendezvous_adapter.py`, `compiler/guesses/precoast.py` | `test_rendezvous_adapter.py`, `test_precoast_bounds.py` |
| Constraint or cost | `constraints/`, `objectives/` | `test_constraint_dispatch.py`, `test_objective_dispatch.py` |
| Dynamics model or force | `dynamics/base.py`, `dynamics/forces.py`, `forces.py`, `relative/dynamics.py` | `test_dynamics_dispatch.py`, `test_cannonball_forces.py` |
| Trajectory guess | `guesses.py`, `compiler/guesses/` | `test_guesses.py`, `test_qlaw_guess.py` |
| Configuration file | `config/io.py`, `config/builder.py`, `config/declarations.py`, `config/environment.py` | `test_config_loader.py`, `test_config_solver.py` |
| Propagation | `propagate.py`, `astro/`, `relative/`, `cislunar/` | `test_propagation_api.py` |
| Execution and recovery | `runner.py`, `solvers/asset.py`, `_asset.py` | `test_runner.py`, `test_asset_retry.py` |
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

The regular solver suite runs a small representative sample. Every fifth
scenario transfers between low orbit and an endpoint at least 500 km above
GEO. Raising and lowering cases exercise both quick and composable inputs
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
