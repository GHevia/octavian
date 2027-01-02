---
template: showcase.html
mission: family
---

# Earth–Moon periodic orbit families

Trace the planar Lyapunov family near L1 by correcting each orbit at a new Jacobi constant. The circular restricted three-body problem treats the spacecraft as massless and the primaries as moving on circular orbits. The barycentric rotating frame uses canonical distance (DU), time (TU) and velocity (DU/TU).

<!-- trajectory -->

## Example run

Across 121 targets, the period went from **2.801038 TU** at C = 3.16 to **3.685820 TU** at C = 3.04. The plot shows selected family members.

The family is computed in the idealized rotating model. Periodic closure alone does not establish stability or station-keeping cost. See the [cislunar design guide](cislunar.md) for the transition to perturbed dynamics.

## Mission code

This excerpt uses the definitions in the [complete Python script](https://github.com/GHevia/octavian/blob/dev/examples/composable/cislunar/34_jacobi_targeted_periodic_orbit_family.py).

```python
jacobi_targets = np.linspace(3.16, 3.04, 121)
for target in jacobi_targets:
    last_mission, seed_trajectory, solved_target = solve_family_member(
        float(target), seed_trajectory,
    )
```

## Reproduce locally

Follow the [ASSET environment setup](../tutorials/getting-started.md#developer-and-contributor-installation).
From the repository root run

```bash
conda run -n octavian-dev python examples/composable/cislunar/34_jacobi_targeted_periodic_orbit_family.py
```

Open `traj_L1_periodic_orbit_family.html` in your browser. Compare the printed summary with the
values above. Solver versions and tolerances can affect the last digits.
