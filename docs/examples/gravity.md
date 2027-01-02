---
template: showcase.html
mission: gravity
---

# Gravity beyond J2

Propagate one initial state under point-mass, J2 and rotating 8×8 EGM2008 gravity. The paths nearly coincide at orbital scale, so the chart shows the 8×8 position minus the J2 position.

<!-- trajectory -->

## Model and results

The initial Earth-centered inertial position is (7000, 0, 200) km and velocity is (0, 7400, 800) m/s. The script samples 401 states over two nominal Kepler periods with an ASSET integrator.

At **11,212.16 s** the separation reached **1,896.95 m**, the maximum among the sampled points. This measures sensitivity to the retained gravity terms. Neither history serves as ground truth.

For a comparison using the same gravity model in two independent implementations,
see [the validation results against Orekit](../validation.md#perturbations-and-earth-gravity).

## Mission code

This excerpt uses the definitions in the [complete executable script](https://github.com/GHevia/octavian/blob/dev/examples/composable/earth_centered/15_spherical_harmonics.py). See [gravity propagation](../tutorials/spherical-harmonics.md) for the model and API.

```python
gravity = SphericalHarmonics.earth(degree=8, order=8, backend="cpp")
harmonic_ode = PerturbedECI(spherical_harmonics=gravity)
```

## Reproduce locally

From the [configured checkout](../tutorials/getting-started.md#developer-and-contributor-installation), run

```bash
conda run -n octavian-dev python examples/composable/earth_centered/15_spherical_harmonics.py
```

Read the last column of `traj_spherical_harmonics.csv` and compare against the PNG. To regenerate the website figure (`gravity.html`) and preview in the checkout, run
`conda run -n octavian-dev python tools/website_plots.py gravity`.
