# Validation and limitations

A converged solve answers a question about a specified numerical model.
Verification checks equations, implementation and discretization. External
validation requires an independent reference appropriate to the application,
such as tracking data with a documented uncertainty model.

## Analytical verification

- The [transfer regressions](https://github.com/GHevia/octavian/blob/dev/tests/test_example_regressions.py)
  compare quick and composable missions with analytical Hohmann solutions.
  In the [Earth example](examples/hohmann.md), set the transfer semi-major
  axis to the average of the two radii. Half its Kepler period gives
  **4,607.511 s**. Use the vis-viva speed at each endpoint to recover the
  two impulse magnitudes.
- The [known-solution tests](https://github.com/GHevia/octavian/blob/dev/tests/test_known_solutions.py)
  check the sign and magnitude of J2 acceleration at the equator and pole.
  [Harmonic tests](https://github.com/GHevia/octavian/blob/dev/tests/test_spherical_harmonics.py)
  include an independent Legendre reference and degree-two equivalence.

## Independent numerical propagation

The [GEO replay](examples/hero.md#check-the-trajectory-independently)
integrates the solved controls using a separate fourth-order Runge–Kutta
implementation. With throttle capped at unity, the endpoint misses the solver
state by about **15.86 km** in the propellant run. Interpolated throttle reached 103.64% before
clipping. This discrepancy matters when translating collocation controls
into commands. Inspect the [replay script](https://github.com/GHevia/octavian/blob/dev/tools/check_geo_spiral.py)
for assumptions about control interpolation and mass depletion.

## Mesh convergence

The [orbit raising example](examples/raising.md) reports 0.626338 kg on
200 LGL5 segments and 0.626353 kg on 800 LGL7 segments. Both segment
count and transcription order changed. These runs show sensitivity and
cannot determine a convergence rate. For a mesh study, hold the model,
order and tolerances fixed, refine the mesh and compare objective values,
terminal residuals and between-node path constraints. Refining the replay
time step alone checks a different error source.

## Optimization regressions

In a [developer checkout](tutorials/getting-started.md#developer-and-contributor-installation),
run the analytical, formulation-equivalence and harmonic checks together.

```bash
conda run -n octavian-dev python -m pytest -q tests/test_known_solutions.py tests/test_example_regressions.py tests/test_spherical_harmonics.py
```

The suite checks selected solutions, including maneuver timing and terminal
elements. Read the tolerances in each test before applying a result to
a new geometry.

## Propagation validation against Orekit {#cross-tool-comparisons}

Octavian’s orbit propagation has been validated against Orekit for
[Earth’s spherical harmonics](#perturbations-and-earth-gravity), J2 and
[solar and lunar gravity](#solar-and-lunar-gravity). These tests compared
six-hour trajectories at 180 s intervals, starting from identical Cartesian
states with matching frames and gravitational parameters.

### Earth’s spherical harmonics {#perturbations-and-earth-gravity}

The largest sampled position difference was **0.327 mm** across
[12 EGM2008 comparisons](tutorials/spherical-harmonics.md#recorded-six-hour-egm2008-result).
The tests covered inclined and near-polar low Earth orbits at 20×20,
100×100 and 200×200, each with two integration tolerance settings.
Octavian and Orekit read the same coefficients independently and used
uniform Earth rotation. All runs met the 1 mm position tolerance.

### Solar and lunar gravity

We tested the Sun and Moon separately and together, with J2 as a separate
Earth gravity case. Octavian used a **1 s RK4 integration step** and
sampled the trajectory every 180 s. The solar and lunar
cases used a true-of-date frame starting at 00:00 UTC on 1 January 2026
and [this Orekit data revision](https://gitlab.orekit.org/orekit/orekit-data/-/tree/baf158744d38ec76cf94e2d396280d545b9f0ba2).
The J2 case used EME2000.

The position column shows how far the propagated trajectories diverged.
To isolate the force equations from integration and ephemeris differences,
we also evaluated both models at identical spacecraft and body positions.
Both columns report the largest sampled difference.

| Perturbation | Position | Perturbing acceleration at matched positions |
| --- | ---: | ---: |
| Sun | 8.22 µm | 6.45 × 10⁻¹⁵ m/s² |
| Moon | 23.37 µm | 5.32 × 10⁻¹⁵ m/s² |
| Sun and Moon | 18.77 µm | 5.37 × 10⁻¹⁵ m/s² |
| J2 | 3.96 µm | 7.83 × 10⁻¹⁵ m/s² |

All four propagated histories met the limits of 0.1 m in position,
10⁻⁴ m/s in velocity and 10⁻⁶ m/s² in acceleration.

### Scope of the comparisons

Six additional two-body checks against Orekit’s analytical and numerical
propagators covered circular and eccentric low Earth orbits and circular
geostationary orbit. All 22 cases passed their respective tolerances with
Octavian 0.5.1 and Orekit-JPype 13.1.8.0. Agreement between implementations
does not establish accuracy against flight data or the optimality of a maneuver.

### Comparing exported trajectories

The [ephemeris tests](https://github.com/GHevia/octavian/blob/dev/tests/test_ephemeris_exports.py)
cover data exchange. For a new comparison, align
epochs, time scales, frames, constants, forces and maneuver conventions
before differencing the [exported histories](tutorials/output-files.md).

## Modeling limits and numerical precision

- [CWH](examples/waypoint.md) linearizes motion near a circular reference.
  Check a perturbed [coupled propagation](examples/drift.md) for longer arcs.
- [CR3BP](examples/libration.md) assumes circular primary motion. Check the
  [model handoff](examples/cislunar.md) before using ephemerides.
- Inspect feasibility and optimization flags separately. A small residual in
  scaled coordinates can still be significant in metres. Recheck dimensional
  constraints and repeat with alternative guesses when local optima matter.
  Printed decimal places describe the computation, not physical uncertainty.

## Citing a run

Cite [Octavian](https://github.com/GHevia/octavian) with the release or
commit and the exact example script. Record the ASSET version, input states,
epoch, units, force model, mesh, tolerances and solver status. Archive any
modified scripts and data alongside the reported result.
