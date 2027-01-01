---
template: showcase.html
mission: trade
---

# Δv versus flight time

Solve a two-impulse transfer twice, adding a time penalty on the second run. The figure shows the time-weighted solution in Earth-centered inertial coordinates, with both reference orbits.

<!-- trajectory -->

## Model and results

Two circular two-body orbits have radii of 7,000 and 10,000 km. The target is 120° from departure in the equatorial plane. Both runs search zero- and one-revolution seeds with a 600–20,000 s time window.

| Time weight | Duration (s) | Total Δv (m/s) |
| ---: | ---: | ---: |
| 0 | 10,440.411 | 1,865.818 |
| 2 | 10,229.994 | 2,228.817 |

The second solution saves **210.417 s** at a cost of about **363 m/s**. Two local solutions do not establish the full trade curve.

## Mission code

This excerpt uses the definitions in the [complete executable script](https://github.com/GHevia/octavian/blob/dev/examples/quick/03_time_tradeoff.py). See [quick transfers](quick.md#03-delta-v-versus-time-trade) for the model and API.

```python
missions = [
    ("dv_only", 0.0),
    ("dv_plus_time", 2.0),
]
```

## Reproduce locally

From the [configured checkout](../tutorials/getting-started.md#developer-and-contributor-installation), run

```bash
conda run -n octavian-dev python examples/quick/03_time_tradeoff.py
```

Compare the two summaries and the XY projections saved by the script. To regenerate the website figure (`trade.html`) and preview in the checkout, run
`conda run -n octavian-dev python tools/website_plots.py trade`.
