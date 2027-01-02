---
template: showcase.html
mission: hero
---

# LEO to GEO spiral

Raise a spacecraft from a circular equatorial orbit of radius 7,000 km
to a circular orbit at geostationary radius (42,164 km). The optimizer
tries to minimize **propellant use** within a 15–90 hour window. Arrival
longitude is free. The plot shows Earth-centered inertial coordinates in
metres. White endpoints mark departure and arrival in the static view.

<!-- trajectory -->

## Model and results

This illustrative vehicle carries 10 kg of propellant on a 20 kg dry bus.
The model assumes up to **1 N** at 2,000 s specific impulse, two-body Earth
gravity and continuous access to power. It does not model eclipses, power
limits, perturbations or station keeping.

The [propellant run](https://github.com/GHevia/octavian/blob/e4d20ed8d03805aa8c69ae3dbcaaa64ba37c7acc/examples/composable/earth_centered/11f_leo_to_geo.py)
used **6.461700 kg** over **221,323.695 s** (61.48 hours) and about
**14.72 revolutions**. On the final 500-segment LGL7 mesh, ASSET reported
`NOTCONVERGED` for optimization and `CONVERGED` for feasibility recovery.
Both terminal element checks passed. This is a feasible candidate. The
minimum propellant requirement remains unknown.

## Mission code

The [complete Python script](https://github.com/GHevia/octavian/blob/dev/examples/composable/earth_centered/11f_leo_to_geo.py)
starts with a tangential spiral at 60% throttle. The optimizer can change
both thrust direction and throttle. The final solve reuses the state and
control history from the coarser mesh.

```python
mission.mesh_nsegs_transfer = 500
mission.solver_options.feasibility_tolerance = 1e-9
orbit_raise.initial_guess = solution.trajectory_guess()
solution = mission.solve()
```

## Reproduce locally

After [setting up ASSET](../tutorials/getting-started.md#developer-and-contributor-installation), run the following
from the repository root and open `traj_leo_to_geo.html`.

```bash
conda run -n octavian-dev python examples/composable/earth_centered/11f_leo_to_geo.py
```

## Check the trajectory independently

Run `conda run -n octavian-dev python tools/check_geo_spiral.py` to repeat
the solve and replay the controls using fixed-step fourth-order Runge–Kutta.
The check fits a cubic through the four control nodes in each LGL7 segment,
caps throttle at one and integrates the two-body equations with mass depletion.

The interpolated commands reached **103.64%** throttle before clipping.
Capping them at 100% changed the trajectory. The table compares the
replayed final state with the solver endpoint.

| Integration steps per segment | Position difference | Velocity difference |
| --- | ---: | ---: |
| 64 | 15,861.36 m | 1.42705 m/s |
| 128 | 15,863.41 m | 1.42724 m/s |

Doubling the integration resolution changed the position mismatch by
about 2.05 m. The roughly 15.86 km discrepancy persists. The solver's
terminal checks alone cannot establish that the replayed commands reach
the target.

## Comparison with a time objective

The [earlier time-weighted script](https://github.com/GHevia/octavian/blob/61f7a0c8bd332674f6fefe4aa8dc6457e17fdc12/examples/composable/earth_centered/11f_leo_to_geo.py)
also changed the initial throttle guess. Its feasible transfer lasted
**133,626.806 s** (37.12 hours) and consumed **6.813 kg** over **9.91
revolutions**. Optimization returned `ACCEPTABLE` and recovery returned
`CONVERGED` on the same final mesh. Both terminal checks passed without
establishing minimum flight time.

Peak requested throttle was 101.84%. With the cap, the replay missed the
endpoint by 17,352.35 m and 1.41035 m/s at 64 steps per segment, and
17,352.04 m and 1.41033 m/s at 128. The 0.31 m change with refinement
was small compared with the roughly 17.35 km discrepancy, which fell
within the default relative tolerance at GEO. Since both the objective
and the guess changed, these two runs cannot isolate the effect of either.
