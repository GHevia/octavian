# Quick API examples

The quick examples use high-level builders for common inertial and relative
impulsive workflows. They are the best starting point when you want a compact
mission script and do not need to manage every phase yourself.

Start with the [Hohmann example](hohmann.md) for an inertial transfer
or a [relative hop](#06-relative-hop) for a deputy moving around a chief.
Run commands from a [developer checkout](../tutorials/getting-started.md#developer-and-contributor-installation).
Read each script from the initial states through the mission and solution.
Copy a script to try different states or bounds.

Quick examples 01–04 propagate departure and target states into full reference
orbits with `propagate.inertial`. Each writes an XY PNG alongside its HTML
using the same basename. Example 04 uses the winning case's target state,
so its reference matches the selected solution.

## Shared quick API terms

| Setting | What it controls |
| --- | --- |
| `initial_state`, `target_state` | Initial and target Cartesian boundary states created with `state(...)`. |
| `mu_m3ps2` | Raw central-body gravitational parameter for backward-compatible or custom-body use. |
| `central_body` | A consistent body preset such as `EARTH`, `MOON`, or `SUN`; body constants override `mu_m3ps2`. |
| `tf_bounds_s` | Allowed final transfer time. This is absolute mission time in the quick API. |
| `nsegs` | Mesh segment count for the optimized transfer. |
| `lambert_grid_size` | Number of time-of-flight samples used while finding Lambert initial guesses. |
| `nrevs_to_try` | Lambert revolution counts to consider. Use `(0,)` for the simplest transfer family. |
| `solver_options` | ASSET solver controls such as `print_level`; pass `SolverOptions(asset_threads=(1, 1))` for deterministic single-threaded ASSET solves in regression tests. |
| `name` | Label used in solution summaries and plot titles. |

Relative quick builders use RIC boundary states. They accept a chief ECI state,
one or more relative targets, exact or CWH dynamics, optional perturbations,
and duration bounds for every coast and transfer.

## 01: Hohmann transfer between circular orbits

[01_two_impulse_free_time.py](https://github.com/GHevia/octavian/blob/dev/examples/quick/01_two_impulse_free_time.py)

Run:

```bash
python examples/quick/01_two_impulse_free_time.py
```

Capability showcased:

- A minimal high-level transfer solve.
- Two impulsive maneuvers.
- Free final time within bounds.
- A circular-orbit target with an analytical Hohmann reference used in tests.

Important choices:

| Code | Purpose |
| --- | --- |
| `R_INITIAL_M = 7_000e3` | Sets the departure circular orbit radius. |
| `R_FINAL_M = 12_000e3` | Sets the arrival circular orbit radius. |
| `target_state` at `[-R_FINAL_M, 0, 0]` | Places the target opposite the start so the transfer resembles a Hohmann half-ellipse. |
| `tf_bounds_s=(3_000.0, 7_000.0)` | Brackets the expected Hohmann transfer time without forcing it exactly. |
| `nsegs=60` | Gives a moderate mesh for a smooth coast arc. |
| `lambert_grid_size=60` | Searches enough Lambert seeds to robustly initialize the optimizer. |
| `nrevs_to_try=(0,)` | Keeps the example focused on the direct zero-revolution solution. |

Expected output:

- Printed solution summary.
- `traj_quick_hohmann_transfer.html`.

[Inspect the solved Hohmann transfer and its reference orbits](hohmann.md).

## 02: Precoast plus circular-orbit transfer

[02_two_impulse_precoast_impulsive_link.py](https://github.com/GHevia/octavian/blob/dev/examples/quick/02_two_impulse_precoast_impulsive_link.py)

Run:

```bash
python examples/quick/02_two_impulse_precoast_impulsive_link.py
```

Capability showcased:

- A bounded loiter before departure.
- A two-phase quick mission.
- Impulsive link behavior without writing the composable phase objects manually.

Important choices:

| Code | Purpose |
| --- | --- |
| `precoast=True` | Builds a precoast phase before the transfer phase. |
| `t1_bounds_s=(1.0, 1_000.0)` | Bounds the precoast end time. The lower bound avoids a degenerate zero-duration phase. |
| `tf_bounds_s=(1_200.0, 12_000.0)` | Keeps final time after the precoast while allowing the optimizer room to choose transfer duration. |
| `precoast_grid_size=12` | Samples twelve candidate departure times before optimization. |
| `lambert_grid_size=50` | Searches transfer seeds for each sampled precoast candidate. |
| `nrevs_to_try=(0,)` | Keeps the example on the direct transfer family. |

Expected output:

- Printed solution summary.
- `traj_quick_precoast_circular_transfer.html`.

## 03: Delta-v versus time trade

[03_time_tradeoff.py](https://github.com/GHevia/octavian/blob/dev/examples/quick/03_time_tradeoff.py)

Run:

```bash
python examples/quick/03_time_tradeoff.py
```

Capability showcased:

- Objective trade studies.
- Same geometry solved twice.
- Delta-v-only behavior compared with a time-weighted solve.

Important choices:

| Code | Purpose |
| --- | --- |
| `missions = [("dv_only", 0.0), ("dv_plus_time", 2.0)]` | Runs the same target with two objective weights. |
| `w_time=0.0` | Minimizes total delta-v only. |
| `w_time=2.0` | Adds a final-time penalty to bias the optimizer toward shorter transfers. |
| `tf_bounds_s=(600.0, 20_000.0)` | Gives both objective settings a broad time window. |
| output tag in filename | Keeps the two result plots separate for comparison. |

Expected output:

- Two printed solution summaries.
- `traj_quick_time_tradeoff_dv_only.html`.
- `traj_quick_time_tradeoff_dv_plus_time.html`.

## 04: Batch target-radius sweep

[04_batch_targets.py](https://github.com/GHevia/octavian/blob/dev/examples/quick/04_batch_targets.py)

Run:

```bash
python examples/quick/04_batch_targets.py
```

Capability showcased:

- Parameter sweeps in plain Python.
- Repeated mission construction.
- Selecting the best converged solution by total delta-v.

Important choices:

| Code | Purpose |
| --- | --- |
| `target_radii_m = np.linspace(8_000e3, 14_000e3, 7)` | Defines seven circular target radii to test. |
| loop over `target_radii_m` | Builds and solves one mission per target. |
| `precoast=True` | Allows each target case to choose departure timing. |
| `t1_bounds_s=(0.0, 6_000.0)` | Bounds the pre-coast duration; a zero lower bound is supported. |
| `tf_bounds_s=(600.0, 20_000.0)` | Bounds final elapsed mission time, including the pre-coast. |
| `nrevs_to_try=(0,)` | Keeps the sweep fast and comparable. |
| `best = min(converged, key=lambda x: x[0])` | Selects the converged case with lowest total delta-v. |

Expected output:

- Per-case printed summary lines.
- Best-case summary.
- `traj_quick_batch_best.html`.

The transfer duration is `tf - t1`, not `tf`. The bounds may overlap:
for each candidate departure time, the solver intersects the remaining final-time
window with its positive minimum transfer duration. It never extends the final
time limit to manufacture a seed. A zero pre-coast lower bound is also valid;
seeding uses the solver's positive minimum pre-coast duration (0.0001 s by
default) so the initial phase has strictly increasing sample times.

## 05: Idealized Sun-centered transfer

[05_sun_centered_transfer.py](https://github.com/GHevia/octavian/blob/dev/examples/quick/05_sun_centered_transfer.py)

Run:

```bash
python examples/quick/05_sun_centered_transfer.py
```

Capability showcased:

- Selecting the built-in `SUN` central body.
- An idealized circular Earth-orbit to circular Mars-orbit Hohmann transfer.
- Heliocentric frame and characteristic scaling metadata in the solution.

The endpoints are synthetic circular heliocentric states. This example does not
yet use planetary ephemerides or patch planet-centered departure and arrival
arcs.

## 06: Relative hop

[06_relative_hop.py](https://github.com/GHevia/octavian/blob/dev/examples/quick/06_relative_hop.py)

Run:

```bash
python examples/quick/06_relative_hop.py
```

Capability showcased:

- A coast before the relative transfer.
- Impulsive departure and arrival burns.
- Exact coupled chief/deputy propagation in the quick API.
- Differential J2 enabled with `Perturbations(j2=True)`.
- RIC trajectory and time-history diagnostic plots.

`relative_hop(...)` returns an ordinary `Mission`. You can inspect or edit its
two phases before solving when a quick design needs one additional constraint
or variable.

Expected outputs:

- `traj_quick_relative_hop.html`.
- `diagnostics_quick_relative_hop.html`.

## 07: Chained relative transfers

[07_relative_transfer_chain.py](https://github.com/GHevia/octavian/blob/dev/examples/quick/07_relative_transfer_chain.py)

Run:

```bash
python examples/quick/07_relative_transfer_chain.py
```

Capability showcased:

- Two relative transfers in one optimization problem.
- An exact post-arrival RIC state at the first target.
- A bounded natural coast before departure for the next target.
- Four impulses: depart, arrive, depart, arrive.
- Per-transfer and per-coast duration bounds.

Add more targets to the `target_states_ric` list to extend the chain. A single
time-bound pair is repeated, while a list of pairs configures each segment
individually.

Expected outputs:

- `traj_quick_relative_transfer_chain.html`.
- `diagnostics_quick_relative_transfer_chain.html`.

## 08: Propagation models

[Compare the propagation functions](https://github.com/GHevia/octavian/blob/dev/examples/quick/08_propagation_models.py)
using the same chief orbit and several relative state representations.
The script also propagates the Earth–Moon L4 equilibrium in canonical units.

```bash
python examples/quick/08_propagation_models.py
```

Compare the printed deputy offsets after 300 seconds with the
[assumptions for each model](../tutorials/propagation.md#available-models).

## When to leave the quick API

Use the [composable API](composable.md) when the mission needs explicit phase boundaries,
continuous links, finite burns, per-phase path constraints, native relative-element
targeting, an arbitrary burn topology, or custom per-phase behavior. The
relative quick builders already support J2, Sun, and Moon perturbations through
exact coupled propagation.
