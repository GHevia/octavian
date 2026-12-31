---
template: showcase.html
mission: rendezvous
---

# Relative rendezvous

A deputy starts 1 km behind a chief in a circular Earth orbit at 400 km altitude. Match position and velocity with two impulses over 1,200–2,400 s. The linear Clohessy–Wiltshire–Hill equations assume small separations. The rotating chief frame uses radial, in-track and cross-track axes, with state in metres and m/s.

<!-- trajectory -->

## Example run

The minimum-Δv run reached the **2,400 s** time bound with a total Δv of **0.729835 m/s**. Compare its path with the fixed 1,800 s reference.

## Mission code

This excerpt uses the definitions in the [complete Python script](https://github.com/GHevia/octavian/blob/dev/examples/composable/relative/16_cwh_relative_rendezvous.py).

```python
dynamics = Dynamics.cwh(
    chief_orbit_radius_m=EARTH.mean_radius_m + 400_000,
    central_body=EARTH, chief_name="Chief",
    reference_length_m=1_000.0,
)
initial_relative_state = state([0, -1000, 0], [0, 0, 0])
```

## Reproduce locally

Follow the [ASSET environment setup](../tutorials/getting-started.md).
From the repository root run

```bash
conda run -n octavian-dev python examples/composable/relative/16_cwh_relative_rendezvous.py
```

Open `traj_composable_cwh_relative_rendezvous.html` in your browser. Compare the printed summary with the
values above. Solver versions and tolerances can affect the last digits.
