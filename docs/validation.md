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

## Comparing Octavian with Orekit through Actium {#cross-tool-comparisons}

[Actium](https://github.com/GHevia/actium) runs Orekit independently of
Octavian. The comparison scripts give both propagators the same initial
state, gravitational parameter, frame and output times. They compare the
resulting position, velocity and acceleration vectors at each sample.

These checks measure agreement between implementations for selected
force models. They cannot establish accuracy against tracking data or
confirm that an optimized trajectory is optimal.

### Two-body propagation

The [six-hour example](https://github.com/GHevia/actium/blob/d6e560dec70dfda71ef9aa70875c93c33755fe94/validation/validate_octavian.py)
compares [`propagate.two_body`](api.md#octavian.propagate.two_body) with
Orekit’s Keplerian propagator at 121 times in EME2000. The largest
position difference was **1.40 × 10⁻⁷ m**.

A [separate regression](https://github.com/GHevia/actium/blob/d6e560dec70dfda71ef9aa70875c93c33755fe94/validation/regression/two_body.py)
compared Octavian’s Cartesian two-body propagation with both analytical and
numerical Orekit propagation. All six comparisons passed the script’s limits
of 1 mm in position, 1 µm/s in velocity and 10⁻⁹ m/s² in acceleration.
The table gives the largest sampled position difference for each orbit.

| Orbit | Duration | Orekit analytical | Orekit numerical |
| --- | ---: | ---: | ---: |
| Circular LEO | 5,400 s | 3.84 × 10⁻⁹ m | 6.32 × 10⁻⁶ m |
| Inclined eccentric LEO | 6,000 s | 1.09 × 10⁻⁸ m | 7.53 × 10⁻⁶ m |
| Circular GEO | 43,200 s | 7.23 × 10⁻⁸ m | 1.05 × 10⁻⁸ m |

Both runs used [Octavian 0.5.1](https://github.com/GHevia/octavian/tree/dd6666a1a9d976c29acaa70c77e4b075227a257e),
[Actium 0.3.0](https://github.com/GHevia/actium/tree/d6e560dec70dfda71ef9aa70875c93c33755fe94)
and Orekit-JPype 13.1.8.0.

### Perturbations and Earth gravity

Actium also reports two six-hour studies with 121 samples per trajectory.

- **J2 and third-body gravity.** The [four recorded cases](https://github.com/GHevia/actium/blob/d6e560dec70dfda71ef9aa70875c93c33755fe94/validation/README.md#j2-sun-and-moon)
  tested J2, the Sun, the Moon and the Sun and Moon together. Maximum
  position differences ranged from **3.376 to 3.400 mm** with a 5 s
  Octavian RK4 step. Repeating the force calculation at identical spacecraft
  and body positions helps separate force-law differences from ephemeris
  and integration effects.
- **Rotating EGM2008 gravity.** All [12 harmonic comparisons](tutorials/spherical-harmonics.md#recorded-six-hour-egm2008-result)
  passed across inclined and near-polar LEO, three degree/order settings
  and two tolerance settings. The largest sampled position difference was
  **0.327 mm**. Both models used uniform Earth rotation and the same
  coefficient file, read independently.

### Reproduce the comparisons

Follow [Actium’s setup guide](https://github.com/GHevia/actium/blob/d6e560dec70dfda71ef9aa70875c93c33755fe94/README.md#octavian-validation)
to install both projects in the same environment. From the Actium checkout,
run the two-body comparisons. They require Java and no external ephemeris data.

```bash
python validation/validate_octavian.py
python validation/regression/two_body.py --details-csv validation/results/two_body_differences.csv
```

The first command saves a plot and CSV in `validation/results/two_body/`.
The second writes the sampled differences for all six comparisons.
[Actium’s regression guide](https://github.com/GHevia/actium/blob/d6e560dec70dfda71ef9aa70875c93c33755fe94/validation/README.md)
gives the commands, reference data and tolerances for the perturbation
and gravity studies. Sun and Moon cases require the Orekit data archive.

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
