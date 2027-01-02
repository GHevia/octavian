# Constraints and objectives

Start with the conditions that make a trajectory feasible. For example, an
arrival on a circular orbit can leave orbital phase free. Fixing a Cartesian
arrival state also selects a point on that orbit.

- [Constraints](concepts.md#constraints) define boundary and path conditions.
- [Variables](concepts.md#variables) expose choices such as departure and arrival impulses.
- [Objectives](concepts.md#objectives) rank feasible solutions by a cost such as propellant or total Δv.

Compare [path constraints](tutorials/mission-patterns.md#pattern-5-add-path-constraints)
with [orbital targets](tutorials/mission-patterns.md#pattern-6-target-orbital-elements).
The [orbit raise](examples/raising.md) combines a minimum radius with a circular arrival.

## Choose what to fix at arrival

Suppose the goal is a circular orbit of radius 8,000 km and any arrival
longitude will do. The following list sets the starting state, a path
limit and two terminal elements. Pass it as the `constraints` argument to
[`Phase`](api.md#octavian.phase.Phase) in the [orbit raising script](examples/raising.md).

```python
from octavian import constraints

conditions = [
    constraints.state(initial_state, where="Front"),
    constraints.min_radius(6_900_000.0, where="Path"),
    constraints.semi_major_axis(8_000_000.0, where="Back"),
    constraints.eccentricity(0.0, where="Back"),
]
```

The radius floor is measured from Earth's center. For an exact rendezvous
at a specified position and velocity, replace the two terminal elements
with [`constraints.state(target_state, where="Back")`](api.md#octavian.constraints.state).
The target must be expressed in the phase's frame.

## Choose what to minimize

For impulsive flight, declare [velocity changes](api.md#octavian.variables.ImpulsiveDeltaV)
and minimize [total Δv](api.md#octavian.objectives.minimize_total_delta_v).
For a powered transfer with a mass state, minimize
[propellant use](api.md#octavian.objectives.minimize_propellant).
A [time penalty](examples/trade.md) changes how the solver ranks trajectories
within the permitted time window.

After solving, check both the [constraint report and optimization status](concepts.md#solution).
The [GEO spiral](examples/hero.md) shows why a feasible result still needs review.
