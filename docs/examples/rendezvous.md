---
template: showcase.html
mission: rendezvous
---

# Relative rendezvous between safety ellipses

A deputy changes formation around a chief spacecraft. Follow the **gold**
departure ellipse to the first impulse, the **cyan** transfer to the second
impulse, then the **green** arrival ellipse. The deputy stays offset from the
chief. The large white dot marks the chief. The oblique view shows the
cross-track motion of both ellipses. Rotate the interactive plot to
inspect separation along each axis.

<!-- trajectory -->

## Dynamics and results

The example converts two sets of D’Amico relative orbital elements into
Cartesian targets. The chief starts with a 7,000 km semi-major axis,
eccentricity 0.001 and inclination 40°. Octavian propagates both vehicles
in Earth-centered inertial coordinates with J2 and solar gravity. It reports
the relative motion in the rotating radial, in-track and cross-track frame
in metres and m/s.

The minimum-Δv solution coasted for **120 s** and transferred for
**1,789.866 s**. The two impulses totaled **4.642139 m/s**.
The additional 5,000 s of motion on either side show the natural drift
from the solved states. The arcs need not close under perturbations.
The term *safety ellipse* describes the formation geometry. This example
does not certify collision avoidance.

## Mission code

The [complete Python script](https://github.com/GHevia/octavian/blob/dev/examples/composable/relative/23_safety_ellipse_transfer.py)
sets the relative boundary conditions and combines a free initial coast
with an impulsive transfer.

```python
dynamics = Dynamics.relative(
    chief_name="Chief",
    chief_initial_state_eci=chief_eci,
    propagation_mode="coupled_eci",
    perturbations=Perturbations(j2=True, sun=True),
    third_body_table_step_s=300.0,
    third_body_table_margin_s=600.0,
)
```

## Reproduce locally

After [setting up ASSET](../tutorials/getting-started.md#developer-and-contributor-installation), run the following
from the repository root and open `traj_safety_ellipse_transfer.html`.

```bash
conda run -n octavian-dev python examples/composable/relative/23_safety_ellipse_transfer.py
```

For a transfer to zero separation, see the [CWH example](composable.md#16-cwh-relative-rendezvous).
