# Release notes

## 0.5.1

ASSET trajectories with a final `CONVERGED` or `ACCEPTABLE` status now
remain available when a physical constraint check warns. A successful
feasibility recovery still leaves optimality unconverged.
Check [the solution diagnostics](concepts.md#solution) before using a
trajectory that requires strict physical tolerances or converged optimality.

## 0.5.0

Quick transfers, hand-built missions and configuration files now use one
compiler and one ASSET solve sequence. You can inspect a quick mission's
constraints, impulses and links in `mission.phases` before solving.

### What changed

- **Rendezvous endpoints.** Adding a path constraint or repeating an arrival
  position or state preserves both endpoints and both burns. Identical
  Cartesian targets are combined. Conflicting targets raise `ValueError`.
  Recheck earlier solutions that relied on these combinations, especially
  the departure position and the reported maneuvers.
- **Mission reuse.** Validation and solving resolve inherited settings on
  copies. You can change a parent phase and solve again without stale
  inherited values on its successors.
- **Extensions.** Custom objectives can implement `Objective.apply`. A
  `DynamicsModel` supplies the state and control layout, equations and
  scaling. Additional state groups can be linked independently of controls.
  See the [worked example](developer-architecture.md#add-an-objective-or-dynamics-model)
  and [layout guide](developer-architecture.md#extend-the-state-or-controls).

### Upgrading from 0.4.x

The top-level `octavian` imports and `mission.solve()` remain available.
Check these cases if you use lower-level APIs or rely on validation side effects.

| Previous usage | How to upgrade |
| --- | --- |
| Reading inherited phase fields after `mission.validate()` | Use `resolved = mission.with_defaults()` and inspect `resolved.phases`. The original declarations stay unchanged. |
| Multiple objectives with the same kind | Choose one weight for that kind. Duplicate and unknown legacy kinds now raise `ValueError`. An explicit zero weight remains valid. |
| Importing `TranslationalModel` from `octavian.models` | For a custom model, subclass `octavian.dynamics.DynamicsModel` and implement `validate`, `state_layout` and `build_ode`. Frame and scale metadata alone no longer select an ODE. |
| Catching `octavian.runner.MissionBuildError` | Remove that import. Catch `ValueError` around mission validation for invalid declarations. For a failed solve, inspect `solution.ok` and `solution.attempts` when using `SolveConfig(raise_on_fail=False)`. |
| Importing internals from `octavian.solvers.compiler` | Use `octavian.compiler` for `resolve_mission` and `compile_mission`. See the [execution trace](developer-architecture.md#follow-a-solve-from-an-example) for the new module locations. |

The legacy result imports from `octavian.solution`, `octavian.result` and
`octavian.solvers.rendezvous` still work. New code can import `Solution`
and `RendezvousResult` directly from `octavian`.
