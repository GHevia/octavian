---
template: showcase.html
mission: hero
---

# LEO to GEO spiral

Start on a circular equatorial orbit of radius 7,000 km. The reference run used a minimum-time objective, targeting a prograde circular orbit at the geostationary
radius of 42,164 km within a 15–90 hour window.
Arrival longitude is free. The plot uses Earth-centered inertial coordinates
in metres. The white endpoints in the static view mark departure and arrival.

<!-- trajectory -->

## Model and results

These numbers and the replay below refer to the time-weighted [reference script at 61f7a0c](https://github.com/GHevia/octavian/blob/61f7a0c8bd332674f6fefe4aa8dc6457e17fdc12/examples/composable/earth_centered/11f_leo_to_geo.py). Check the objective before comparing another run.

This illustrative vehicle carries 10 kg of propellant on a 20 kg dry bus.
The model assumes up to **1 N** at 2,000 s specific impulse, two-body Earth
gravity and continuous access to power. It does not model eclipses, power
limits, perturbations or station keeping.

ASSET returned a **feasible transfer** lasting **133,626.806 s** (37.12 hours)
with **6.813 kg** of propellant used over **9.91 revolutions**. On the final
500-segment LGL7 mesh, optimization returned `ACCEPTABLE` and feasibility
recovery returned `CONVERGED`. Both terminal element checks passed on the
returned trajectory. The run did not establish a minimum flight time.

A separate [replay with a hard throttle
limit](#check-the-trajectory-independently) ended 17.35 km from its endpoint,
which is within the default relative tolerance at GEO.

## Mission code

The [complete Python script](https://github.com/GHevia/octavian/blob/61f7a0c8bd332674f6fefe4aa8dc6457e17fdc12/examples/composable/earth_centered/11f_leo_to_geo.py)
uses an initial tangential spiral as a guess. The optimizer chooses thrust
direction and throttle. The final solve reuses the earlier state and control history.

```python
mission.mesh_nsegs_transfer = 500
mission.solver_options.feasibility_tolerance = 1e-9
orbit_raise.initial_guess = solution.trajectory_guess()
solution = mission.solve()
```

## Reproduce locally

After [setting up ASSET](../tutorials/getting-started.md#developer-and-contributor-installation), run the following
from the reference checkout and open `traj_leo_to_geo.html`.

```bash
conda run -n octavian-dev python examples/composable/earth_centered/11f_leo_to_geo.py
```

## Check the trajectory independently

Run `conda run -n octavian-dev python tools/check_geo_spiral.py` to repeat
the solve and replay the controls using fixed-step fourth-order Runge–Kutta.
The check fits a cubic through the four control nodes in each LGL7 segment,
caps throttle at one and integrates the two-body equations with mass depletion.

The interpolated throttle peaked at **101.84%** before clipping. With the
100% cap enforced, the replay produced these differences from the solver’s
terminal state.

| Integration steps per segment | Position difference | Velocity difference |
| --- | ---: | ---: |
| 64 | 17,352.35 m | 1.41035 m/s |
| 128 | 17,352.04 m | 1.41033 m/s |

Doubling the integration resolution changed the position difference by
about 0.31 m. The discrepancy persists under this control interpolation
and throttle limit. Passing the solver’s terminal checks alone does not
establish that the replayed thrust commands reach the target.
