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
