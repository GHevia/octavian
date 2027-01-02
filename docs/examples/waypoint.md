---
template: showcase.html
mission: waypoint
---

# Three-burn rendezvous

Minimize total Δv while passing through a fixed waypoint and stopping 100 m behind the chief. Gold rings show impulses in the in-track (horizontal) and radial (vertical) projection.

<!-- trajectory -->

## Model and results

The linear Clohessy–Wiltshire model assumes a circular chief orbit 400 km above the mean Earth radius. Coordinates are radial, in-track and cross-track (RIC) in metres. The deputy starts at (0, −1000, 100) and passes through (100, −500, 50).

The initial coast lasted **172.293 s**. Both transfer arcs reached their 800 s upper bounds. The burns cost **0.709859**, **1.208017** and **0.581666 m/s**, totaling **2.499542 m/s**. Check the geometry with nonlinear dynamics before applying this linear design to larger separations.

## Mission code

This excerpt uses the definitions in the [complete executable script](https://github.com/GHevia/octavian/blob/dev/examples/composable/relative/25_relative_three_burn_transfer.py). See [relative motion](../relative.md) for the model and API.

```python
constraints_for_second_leg = [
    constraints.position(midpoint_seed_ric.r_m, where="Front"),
    constraints.state(target_ric, where="Back"),
]
```

## Reproduce locally

From the [configured checkout](../tutorials/getting-started.md#developer-and-contributor-installation), run

```bash
conda run -n octavian-dev python examples/composable/relative/25_relative_three_burn_transfer.py
```

Inspect the three burn times in the summary and the final velocity in the diagnostics HTML. To regenerate the website figure (`traj_composable_relative_three_burn.html`) and preview in the checkout, run
`conda run -n octavian-dev python tools/website_plots.py waypoint`.
