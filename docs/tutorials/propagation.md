# Analysis propagation

If you know the initial state and want to see where the spacecraft goes,
choose a model and a sequence of output times. [`octavian.propagate`](../api.md#octavian.propagate)
returns the state history without running an optimizer. Use a
[mission](mission-patterns.md) when you want the solver to choose maneuvers
or flight times.

See the [gravity comparison](../examples/gravity.md) and [formation drift](../examples/drift.md)
for two ways to interpret the resulting histories. The
[Orekit comparisons through Actium](../validation.md#cross-tool-comparisons)
show how closely the propagators agree when they use the same force model.

## Available models

| Call | Model | Return |
| --- | --- | --- |
| [`propagate.inertial`](../api.md#octavian.propagate.inertial) | Cartesian RK4 with optional harmonics or J2, third-body gravity, drag, and SRP | `[r, v, time]` array |
| [`propagate.mean_elements`](../api.md#octavian.propagate.mean_elements) | First-order secular J2 with paired short-period reconstruction | `MeanElementHistory` |
| [`propagate.two_body`](../api.md#octavian.propagate.two_body) | Elliptic point-mass inertial motion | `[r, v, time]` array |
| [`propagate.cwh`](../api.md#octavian.propagate.cwh) | Linear circular-chief CWH | `[RIC state, time]` array |
| [`propagate.nonlinear_ric`](../api.md#octavian.propagate.nonlinear_ric) | Exact circular-chief RIC before linearization | `[RIC state, time]` array |
| [`propagate.relative`](../api.md#octavian.propagate.relative) | Coupled chief/deputy absolute states | `RelativePropagationResult` |
| [`propagate.relative_elements`](../api.md#octavian.propagate.relative_elements) | D'Amico or classical relative elements | `RelativeElementPropagationResult` |
| [`propagate.cr3bp`](../api.md#octavian.propagate.cr3bp) | Dimensional or canonical synodic CR3BP | `[state, time]` array |

Every ordinary state-history array has seven columns, with time last. Relative result objects also retain the related histories for the same times.

## Inertial propagation with optional perturbations

[`propagate.inertial`](../api.md#octavian.propagate.inertial) is the Earth-centered counterpart to `propagate.cr3bp`:
it takes a Cartesian initial state and output times and returns `[r, v, t]`
rows in SI units. It integrates Cartesian equations directly, including for
circular and equatorial states. No solver or mission is needed.

```python
import numpy as np
from octavian import EARTH, Perturbations, propagate, state

initial = state([7_000_000.0, 0.0, 0.0], [0.0, 7_500.0, 200.0])
times_s = np.linspace(0.0, 6_000.0, 361)
reference = propagate.inertial(initial, times_s)
j2_reference = propagate.inertial(
    initial, times_s, central_body=EARTH,
    perturbations=Perturbations(j2=True), max_step_s=10.0,
)
```

The default force is point-mass gravity. Optional forces share the existing
relative propagator's implementation: spherical harmonics or J2, Moon/Sun gravity, cannonball drag,
and cannonball SRP. Moon/Sun gravity or SRP requires `initial_epoch` and uses
Earth-centered TOD ephemerides; supply the initial state in that frame.
Drag/SRP also requires `spacecraft` with mass and positive corresponding
cannonball areas. Spacecraft mass remains constant; this is unpowered propagation.

Times must be strictly monotonic with zero at the first or last sample.
Backward histories are supported. Fixed-step RK4 shortens its internal steps
to hit the requested times; `max_step_s` (default 10 seconds) controls accuracy
independently of output spacing. Reduce the step to check convergence for long
or demanding trajectories. `ephemeris_step_s` controls Sun/Moon interpolation.

Pass the history directly as `reference_trajectories=[{"name": "Reference",
"traj": reference}]` to a trajectory visualizer. For an elliptic orbit, its
nominal Keplerian period is a useful display span; perturbed orbits need not
close after that time. See the [reference plotting guide](output-files.md#reference-trajectories).

## Mean elements and short-period reconstruction

For a long unpowered arc, use `propagate.mean_elements` to study how J2
rotates the orbit over time. Use `history.to_osculating()` when you need
instantaneous positions and velocities for a plot or a numerical comparison.
You can inspect the mean history without paying for Cartesian reconstruction.

### Start from a mean orbit

This example describes a circular mean orbit inclined 40° to Earth's equator.
The input is a **semi-major axis** measured from Earth's center in meters.
All four angles are in degrees. Supply **mean anomaly** at the initial epoch.

```python
import numpy as np
from octavian import EARTH, MeanElements, mean_to_osculating, osculating_to_mean, propagate

orbit = MeanElements.from_classical(
    a_m=7_000_000.0,
    e=0.0,
    inclination_deg=40.0,
    raan_deg=0.0,
    argp_deg=0.0,
    mean_anomaly_deg=0.0,
)
print(orbit.a_m, orbit.e, orbit.inclination_deg)

times_s = np.linspace(0, 2 * 86400, 289)
history = propagate.mean_elements(orbit, times_s, central_body=EARTH)
mean_rows = history.elements              # (289, 6), mean longitude stays unwrapped
cartesian_rows = history.to_osculating()  # (289, 7), x, y, z, vx, vy, vz, time
```

For circular orbits, set the argument of periapsis (`argp_deg`) to zero and
include its angular offset in the mean anomaly. For equatorial orbits, set
the right ascension of the ascending node (`raan_deg`) to zero and include
its offset in the argument of periapsis. When both apply, put the full
mean longitude in `mean_anomaly_deg`.

Output times are strictly increasing or decreasing seconds from the input
epoch. Use negative times for earlier states. The model keeps mean semi-major
axis, eccentricity and inclination fixed. The node, periapsis and mean anomaly
advance at their [first-order secular J2 rates](https://ocw.mit.edu/courses/12-540-principles-of-the-global-positioning-system-spring-2012/2e7e22888dd18714ed32cbd3a592c520_MIT12_540S12_lec5.pdf).

### Start from position and velocity

Use a Cartesian `BoundaryState` in the central body's equatorial inertial
frame, with position in meters and velocity in meters per second. Here we
generate one from the same orbit so the two starting points can be compared.

```python
initial = mean_to_osculating(orbit, central_body=EARTH)
recovered = osculating_to_mean(initial, central_body=EARTH)
print(recovered.a_m, recovered.e, recovered.inclination_deg)
```

Use the same central body, `j2` setting and sampling policy in both directions.
Cartesian coordinates cannot encode completed revolutions. The inverse
returns a longitude near its principal branch. Subsequent propagation
preserves revolution counts.

The direct `MeanElements` constructor and each row of `history.elements`
use the following modified equinoctial coordinates.

| Field | Meaning | Units |
| --- | --- | --- |
| `p_m` | Semi-latus rectum, a(1 − e²) | m |
| `f`, `g` | e cos(Ω + ω), e sin(Ω + ω) | dimensionless |
| `h`, `k` | tan(i/2) cos Ω, tan(i/2) sin Ω | dimensionless |
| `mean_longitude_rad` | Ω + ω + M, unwrapped | rad |

### Choose and verify the Fourier grid

The output times control **when** you get a state. The Fourier grid controls
how well the model resolves motion **within one revolution**. Increasing the
number of output times cannot fix a coarse Fourier grid.

Leave `samples=None` for automatic selection. Octavian starts at 128 samples
per revolution and doubles the grid to resolve faster motion near periapsis.
For example, e = 0.9 uses 2,048 samples. If more than 65,536 are needed,
automatic selection raises an error before allocating the grid. For an
explicit grid, use an even integer of at least 32. A `RuntimeWarning` means
the requested grid falls below the periapsis resolution estimate. Octavian
still uses the value you supplied.

To check sampling accuracy, compare the reconstructed positions on two grids.
A forward and inverse conversion on a single grid can hide sampling error.

```python
finer = propagate.mean_elements(orbit, times_s, central_body=EARTH, samples=2 * history.samples)
difference_m = np.linalg.norm(finer.to_osculating()[:, :3] - cartesian_rows[:, :3], axis=1)
print(history.samples, difference_m.max())
```

Compare the maximum difference with your position tolerance. For an eccentric
orbit, include times near periapsis. With `j2=False` or a zero J2 coefficient,
motion is Keplerian, no Fourier grid is needed and `history.samples` is zero.

### Interpret the result

Octavian defines short-period corrections to have zero average over
unperturbed mean longitude. This convention differs from Brouwer–Lyddane,
DSST and SGP4/TLE elements. See the [implementation notes](../developer-architecture.md#mean-element-analysis)
for the rate equations and reconstruction.

- Use bound elliptic orbits with positive semi-major axis and 0 ≤ e < 1.
  The prograde coordinates require 1 + cos(i) ≥ 10⁻⁶, excluding inclinations
  within about 0.081° of 180°.
- The first-order model rejects |J2| (R / periapsis radius)² above 0.05.
  Passing the guard does not guarantee a particular accuracy. Compare against
  `propagate.inertial` with J2 enabled for the orbit and duration of interest.
  A finer grid cannot remove accumulated second-order phase error.
- This unpowered model omits thrust, drag, SRP, third bodies and higher
  harmonics. Q-law's `averaged=True` controls its thrust steering only.
- A mean circular orbit generally has nonzero instantaneous eccentricity.
  Mission element constraints target osculating elements. Converting a mean
  target to a Cartesian endpoint also fixes the arrival phase.

[Example 11e](https://github.com/GHevia/octavian/blob/dev/examples/composable/earth_centered/11e_mean_element_propagation.py)
compares both models from the same Cartesian state and plots element
oscillations and accumulated position error over two days.

## Inertial and reduced relative histories

```python
import numpy as np
from octavian import CR3BPSystem, EARTH, Perturbations, propagate, state

radius_m = EARTH.mean_radius_m + 500_000.0
chief = state(
    [radius_m, 0.0, 0.0],
    [0.0, np.sqrt(EARTH.mu_m3ps2 / radius_m), 0.0],
)
times_s = np.linspace(0.0, 600.0, 13)

inertial = propagate.inertial(chief, times_s)

mean_motion = np.sqrt(EARTH.mu_m3ps2 / radius_m**3)
relative = propagate.cwh(
    [100.0, -500.0, 0.0, 0.0, 0.02, 0.0],
    times_s,
    mean_motion_radps=mean_motion,
)
```

CWH is deliberately named in the call. Use `nonlinear_ric` when the full
circular-chief relative equations are needed, or `relative` to propagate an
arbitrary chief and deputy as absolute Cartesian states.

## Coupled relative propagation

```python
relative_initial = state(
    [100.0, -500.0, 0.0],
    [0.0, 0.02, 0.0],
)
result = propagate.relative(
    chief,
    relative_initial,
    times_s,
    perturbations=Perturbations(j2=True),
)

ric = result.relative_trajectory_ric
chief_eci = result.chief_trajectory_eci
deputy_eci = result.deputy_trajectory_eci
```

The same call accepts Moon/Sun gravity, drag, and SRP. Supply
`chief_spacecraft` and `deputy_spacecraft` for differential cannonball forces,
and `initial_epoch` whenever an ephemeris is required.

## Relative elements without duplicate propagation

`relative_elements` returns both representations from one coupled numerical
history:

```python
result = propagate.relative_elements(
    initial_roe,
    times_s,
    chief_initial_state_eci=chief,
    mu_m3ps2=EARTH.mu_m3ps2,
    perturbations=Perturbations(j2=True, drag=True),
    chief_spacecraft=chief_vehicle,
    deputy_spacecraft=deputy_vehicle,
)

osculating_elements = result.elements
ric_for_plotting = result.ric
```

`result.representation` records whether the native rows are D'Amico or
classical relative elements, and `result.times_s` returns their shared time
vector.

## CR3BP

```python
system = CR3BPSystem.earth_moon()
l4 = state(
    system.lagrange_points(dimensional=False)["L4"],
    [0.0, 0.0, 0.0],
)
history = propagate.cr3bp(
    l4,
    [0.0, 0.01],
    system=system,
    dimensional=False,
)
```

The `dimensional` flag applies to both state and time. See the [cislunar tutorial](cislunar-cr3bp.md) for conversions, Jacobi diagnostics, and composable optimization.

## Domain-specific imports {#specialized-functions-remain-available}

You can also import
`octavian.relative.propagate_cwh`,
`octavian.relative.propagate_relative_numerical`, and
`octavian.cislunar.propagate_cr3bp` directly from their scientific modules.

The complete executable overview is
[08 propagation models](https://github.com/GHevia/octavian/blob/dev/examples/quick/08_propagation_models.py).

## Native two-body integration

For adaptive numerical point-mass propagation, `TwoBodyECI` defaults to
ASSET's specialized C++ Kepler ODE and integrator. Its entire integration
loop runs in C++, with no Python force callbacks. This uses the existing
ASSET wheel and needs no additional extension build.

```python
from octavian import EARTH
from octavian.dynamics import TwoBodyECI

ode = TwoBodyECI(mu_m3ps2=EARTH.mu_m3ps2)
integrator = ode.integrator(10.0)  # Initial step in seconds.
integrator.setAbsTol(1e-7)
history = integrator.integrate_dense(
    [7e6, 0.0, 0.0, 0.0, 7500.0, 0.0, 0.0], 6000.0, 401
)
```

Rows contain `[r, v, time]` in SI units. Pass `backend="expression"` to
compare against the generic ASSET expression integrator. Both are compiled;
the specialized backend also specializes the integration loop for Kepler
dynamics. Both support phase creation and variable groups.
`propagate.two_body` uses ASSET's analytical C++ Cartesian Kepler
propagation when ASSET is installed; it is useful for direct evaluation at
arbitrary times. The numerical integrator above is a separate option.

`native/spherical_harmonics/runtime_comparison.py` reports raw integration
times and checks agreement between the two numerical backends.
