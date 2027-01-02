# Relative motion

Describe the deputy in the chief's radial, in-track and cross-track frame.
For small separations about a circular chief orbit, start with the
[linear CWH rendezvous](examples/composable.md#16-cwh-relative-rendezvous). Compare it with the
[safety-ellipse transfer](examples/rendezvous.md) and the [nonlinear and coupled models](tutorials/propagation.md#coupled-relative-propagation)
when the linear assumptions become restrictive.

## Build a proximity operation

- [Optimize a CWH transfer](tutorials/mission-patterns.md#pattern-12-optimize-relative-motion-with-cwh).
- [Constrain safety and lighting geometry](tutorials/mission-patterns.md#pattern-13-add-relative-safety-and-lighting-geometry).
- [Link finite burns and coasts](tutorials/mission-patterns.md#pattern-14-compose-relative-finite-burns-and-coasts).
- [Browse relative mission scripts](examples/capabilities.md#relative-motion-composable-missions).

## Choose the dynamics

The chief defines the moving frame. **Radial** points away from the central
body, **cross-track** follows the chief's orbital angular momentum, and
**in-track** completes the right-handed RIC frame. Use metres for offsets
and metres per second for relative velocities.

| Question | Starting point | Example |
| --- | --- | --- |
| Where should the deputy burn near a circular chief? | [`Dynamics.cwh`](api.md#octavian.models.Dynamics.cwh) for a linear first design | [Three-burn rendezvous](examples/waypoint.md) |
| How does the orbit change under J2 or solar gravity? | [`Dynamics.relative`](api.md#octavian.models.Dynamics.relative) with `propagation_mode="coupled_eci"` | [Safety ellipse transfer](examples/rendezvous.md) |
| How will an existing formation drift without burns? | [`propagate.relative_elements`](api.md#octavian.propagate.relative_elements) for an element history and RIC view | [Formation drift](examples/drift.md) |

For the complete set of [relative formulations](concepts.md#relative-motion),
check which state the solver integrates and which forces are supported.
The RIC plot alone cannot tell you which formulation produced it.
