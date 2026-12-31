---
template: showcase.html
mission: hero
---

# LEO to GEO spiral

Start on a circular equatorial orbit of radius 7,000 km. Minimize flight time
to a prograde circular orbit at the geostationary radius of 42,164 km.
Arrival longitude is free. The plot uses Earth-centered inertial coordinates
in metres. The white endpoints in the static view mark departure and arrival.

<!-- trajectory -->

## Model and results

This illustrative vehicle carries 8 kg of propellant on a 20 kg dry bus.
The model assumes up to **1.8 N** at 1,800 s specific impulse, two-body Earth
gravity and continuous access to power. It does not model eclipses, power
limits, perturbations or station keeping.

The optimizer converged on a **71,540.712 s** transfer (about 19.87 hours)
using **7.295 kg** of propellant over approximately **4.74 revolutions**.
The final solve used 500 LGL7 segments. Its flight time differed by about
0.002 s from the converged 250-segment run. This is a local numerical
solution for these assumptions.

## Mission code

The [complete Python script](https://github.com/GHevia/octavian/blob/dev/examples/composable/earth_centered/11f_leo_to_geo.py)
uses an initial tangential spiral as a guess. The optimizer chooses thrust
direction and throttle. The final solve reuses the earlier state and control history.

```python
mission.mesh_nsegs_transfer = 500
mission.solver_options.feasibility_tolerance = 1e-9
orbit_raise.initial_guess = solution.trajectory_guess()
solution = mission.solve()
```

## Reproduce locally

After [setting up ASSET](../tutorials/getting-started.md), run the following
from the repository root and open `traj_leo_to_geo.html`.

```bash
conda run -n octavian-dev python examples/composable/earth_centered/11f_leo_to_geo.py
```

## Check the trajectory independently

Run `conda run -n octavian-dev python tools/check_geo_spiral.py` to repeat
the solve and replay the controls using fixed-step fourth-order Runge–Kutta.
The check fits a cubic through the four control nodes in each LGL7 segment,
caps throttle at one and integrates the two-body equations with mass depletion.

In this run the peak interpolated throttle was 1.000009775 before clipping.
At 128 steps per segment the terminal position differed from the optimizer
by **5.246 m** and velocity by **0.000541 m/s**. At 64 steps the position
difference was also 5.246 m to three decimals. These differences measure
numerical agreement within the same physical model. They do not estimate
real-world navigation accuracy.
