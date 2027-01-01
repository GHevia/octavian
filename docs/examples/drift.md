---
template: showcase.html
mission: drift
---

# Formation drift under J2 and solar gravity

Propagate a chief and deputy for six hours to see how a small difference in semi-major axis changes their separation. The preview shows in-track distance horizontally and radial distance vertically, in metres.

<!-- trajectory -->

## Model and results

The chief starts at a semi-major axis of 7,000 km, eccentricity 0.001 and inclination 40°. The initial relative semi-major axis corresponds to 200 m. Octavian propagates both vehicles in Earth-centered inertial coordinates and reconstructs the rotating RIC history.

The final relative mean longitude was **−0.00142646 rad** in the analytical two-body model and **−0.00117804 rad** in the perturbed osculating elements. These formulations use different assumptions. Their difference cannot isolate integration error.

## Mission code

This excerpt uses the definitions in the [complete executable script](https://github.com/GHevia/octavian/blob/dev/examples/composable/relative/26_perturbed_relative_element_propagation.py). See [relative element propagation](../api.md#octavian.propagate.relative_elements) for the model and API.

```python
force_model = Perturbations(j2=True, sun=True)
times_s = np.linspace(0.0, 6.0 * 3_600.0, 145)
```

## Reproduce locally

From the [configured checkout](../tutorials/getting-started.md#developer-and-contributor-installation), run

```bash
conda run -n octavian-dev python examples/composable/relative/26_perturbed_relative_element_propagation.py
```

Compare the second component of the two printed element vectors. To regenerate the website figure (`traj_perturbed_relative_elements.html`) and preview in the checkout, run
`conda run -n octavian-dev python tools/website_plots.py drift`.
