---
template: showcase.html
mission: libration
---

# L1 to L2 transfer

Minimize the sum of two impulses linking planar Lyapunov orbits around Earth–Moon L1 and L2. The static view focuses on the synodic XY plane near the Moon. Gold rings mark the burns.

<!-- trajectory -->

## Model and results

The circular restricted three-body model uses circular primary orbits and a massless test particle. The script converts canonical crossings to SI states in the rotating barycentric frame. Plot coordinates are in km.

Departure cost **334.378905 m/s** and insertion cost **662.388003 m/s**, totaling **996.766908 m/s**. The elapsed time including both coasts was **2.089088134 canonical time units**. The trajectory would need retargeting for an ephemeris model.

## Mission code

This excerpt uses the definitions in the [complete executable script](https://github.com/GHevia/octavian/blob/dev/examples/composable/cislunar/31_periodic_orbit_transfer.py). See [cislunar design](cislunar.md) for the model and API.

```python
dynamics = Dynamics.cr3bp()
transfer_objectives = [objectives.minimize_total_delta_v()]
```

## Reproduce locally

From the [configured checkout](../tutorials/getting-started.md#developer-and-contributor-installation), run

```bash
conda run -n octavian-dev python examples/composable/cislunar/31_periodic_orbit_transfer.py
```

Compare the focused PNG with the wider Earth–Moon HTML view. To regenerate the website figure (`traj_L1_to_L2_periodic_orbits.html`) and preview in the checkout, run
`conda run -n octavian-dev python tools/website_plots.py libration`.
