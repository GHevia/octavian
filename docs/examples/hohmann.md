---
template: showcase.html
mission: hohmann
---

# Hohmann transfer

Transfer between circular Earth orbits of radii 7,000 and 12,000 km. The endpoints lie on opposite sides of Earth in the equatorial inertial XY plane. Under two-body gravity, the solver chooses two instantaneous velocity changes and a coast of 3,000–7,000 s. Positions are in metres and velocities in m/s.

<!-- trajectory -->

## Example run

The transfer took **4,607.511 s**. Departure and arrival impulses of 934.978 and 816.124 m/s gave a total Δv of **1,751.102 m/s**.

The [analytical regression](../validation.md#analytical-verification) checks this geometry against the half-period and endpoint speeds of a two-body transfer ellipse. Finite burn durations and perturbations are excluded.

## Mission code

This excerpt uses the definitions in the [complete Python script](https://github.com/GHevia/octavian/blob/dev/examples/quick/01_two_impulse_free_time.py).

```python
mission = two_burn_rendezvous(
    initial_state, target_state, mu_m3ps2=MU,
    tf_bounds_s=(3000, 7000), nrevs_to_try=(0,),
)
solution = mission.solve()
```

## Reproduce locally

Follow the [ASSET environment setup](../tutorials/getting-started.md#developer-and-contributor-installation).
From the repository root run

```bash
conda run -n octavian-dev python examples/quick/01_two_impulse_free_time.py
```

Open `traj_quick_hohmann_transfer.html` in your browser. Compare the printed summary with the
values above. Solver versions and tolerances can affect the last digits.
