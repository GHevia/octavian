---
template: showcase.html
mission: chemical
---

# Chemical transfer with J2

Match a target position and velocity near a 7,000 km circular orbit. Two finite burns bracket an unpowered coast. The static view projects the trajectory onto the Earth-centered inertial XY plane.

<!-- trajectory -->

## Model and results

The vehicle starts with a dry mass of 500 kg and 50 kg of propellant. The 2,000 N engine has a specific impulse of 320 s. All phases use degree 2, order 0 Earth gravity and SI states.

The run lasted **2,395.445 s** and consumed **6.131875 kg** of propellant, equivalent to **35.183052 m/s**. The objective weight is zero. This establishes feasibility under the model and leaves the minimum fuel requirement open.

## Mission code

This excerpt uses the definitions in the [complete executable script](https://github.com/GHevia/octavian/blob/dev/examples/composable/earth_centered/08_chemical_burn_j2.py). See [spherical harmonics](../tutorials/spherical-harmonics.md) for the model and API.

```python
gravity = SphericalHarmonics.earth(degree=2, order=0)
dynamics = Dynamics(perturbations=Perturbations(spherical_harmonics=gravity))
```

## Reproduce locally

From the [configured checkout](../tutorials/getting-started.md#developer-and-contributor-installation), run

```bash
conda run -n octavian-dev python examples/composable/earth_centered/08_chemical_burn_j2.py
```

Check each burn in the printed mass summary. To regenerate the website figure (`traj_composable_chemical_burn_j2.html`) and preview in the checkout, run
`conda run -n octavian-dev python tools/website_plots.py chemical`.
