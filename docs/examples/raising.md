---
template: showcase.html
mission: raising
---

# Low-thrust orbit raising

Raise a spacecraft from a circular orbit of radius 7,000 km to a circular orbit of radius 8,000 km. A 100 mN thruster with 1,800 s specific impulse changes the vehicle mass during the burn. The Earth-centered inertial model uses two-body gravity and SI units. Minimize propellant over 36–36.2 hours while leaving arrival phase free.

<!-- trajectory -->

## Example run

The website uses 800 LGL7 segments. This run used **0.626353 kg** of propellant in **130,063.039 s**. The original 200-segment LGL5 example used 0.626338 kg in 130,041.217 s. The different meshes give slightly different numerical solutions.

## Mission code

This excerpt uses the definitions in the [complete Python script](https://github.com/GHevia/octavian/blob/dev/examples/composable/earth_centered/11_low_thrust_orbit_raise.py).

```python
constraints_for_phase = [
    constraints.state(initial_state, where="Front"),
    constraints.min_radius(6_900_000.0),
    constraints.semi_major_axis(TARGET_RADIUS_M, where="Back"),
    constraints.eccentricity(0.0, where="Back"),
]
```

## Reproduce locally

Follow the [ASSET environment setup](../tutorials/getting-started.md#developer-and-contributor-installation).
From the repository root run

```bash
conda run -n octavian-dev python examples/composable/earth_centered/11_low_thrust_orbit_raise.py
```

Open `traj_composable_low_thrust_orbit_raise.html` for the original mesh.
To reproduce the denser website version run
`conda run -n octavian-dev python tools/website_plots.py raising`.
