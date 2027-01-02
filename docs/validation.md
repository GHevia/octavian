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
selected two-body, J2, solar and lunar gravity, and EGM2008 cases.
All 22 regression cases passed their position, velocity and acceleration
tolerances. The runs used Octavian 0.5.1 and Orekit-JPype 13.1.8.0.

Each comparison starts from the same Cartesian state and uses matching
frames, gravitational parameters and sample times. We report the largest
Euclidean distance between the two positions at those times. This measures
agreement between independent implementations. It does not establish
accuracy against flight data or the optimality of a maneuver.

### Two-body propagation

For each orbit, we compared Octavian’s Cartesian two-body solution with
Orekit’s analytical and numerical propagators in the EME2000 frame.
All six cases stayed within 1 mm in position, 1 µm/s in velocity and
10⁻⁹ m/s² in acceleration.

| Orbit | Duration | Orekit analytical | Orekit numerical |
| --- | ---: | ---: | ---: |
| Circular LEO | 5,400 s | 3.84 × 10⁻⁹ m | 6.32 × 10⁻⁶ m |
| Inclined eccentric LEO | 6,000 s | 1.09 × 10⁻⁸ m | 7.53 × 10⁻⁶ m |
| Circular GEO | 43,200 s | 7.23 × 10⁻⁸ m | 1.05 × 10⁻⁸ m |

### Perturbations and Earth gravity

The following studies each sampled six hours of flight at 180 s intervals.

- **J2 and third-body gravity.** The largest position differences were
  **3.399 mm** for J2, **3.389 mm** for the Sun, **3.379 mm** for the Moon
  and **3.377 mm** for the Sun and Moon together. Octavian used a 5 s RK4
  step. The J2 run used EME2000. The solar and lunar runs used a matching
  true-of-date frame starting at 00:00 UTC on 1 January 2026 and
  [this Orekit data revision](https://gitlab.orekit.org/orekit/orekit-data/-/tree/baf158744d38ec76cf94e2d396280d545b9f0ba2).
  The four cases used limits of 0.1 m, 10⁻⁴ m/s and 10⁻⁶ m/s².
- **Rotating EGM2008 gravity.** The largest position difference across
  [12 comparisons](tutorials/spherical-harmonics.md#recorded-six-hour-egm2008-result)
  was **0.327 mm**. These runs covered inclined and near-polar low Earth
  orbits, three degree/order settings and two integration tolerances.
  Both models used uniform Earth rotation and read the same coefficients
  independently.

### Check a two-body orbit yourself {#reproduce-the-comparisons}

With [Octavian installed](tutorials/getting-started.md), save
[check_orekit.py](assets/check_orekit.py){download="check_orekit.py"} and the
[Orekit reference positions](assets/orekit-two-body.csv){download="orekit-two-body.csv"} in the same
folder. Run `python check_orekit.py` there. The reference file contains
121 positions from Orekit’s Keplerian propagator over six hours, so you
can run this check offline.

This additional example uses [`propagate.two_body`](api.md#octavian.propagate.two_body)
with an EME2000 initial state in metres and metres per second. The maximum
position difference in our run was **1.40 × 10⁻⁷ m**. The last digits can
vary across platforms. The script checks against the 1 mm position tolerance.

```python
--8<-- "docs/assets/check_orekit.py"
```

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
