---
template: api.html
hide: [navigation]
---

# API Reference

<form id="api-finder" role="search" aria-label="API symbols" hidden>
  <label for="api-query">Find an API symbol</label>
  <input type="search" id="api-query" placeholder="Phase, Mission.solve, propagate.inertial…" autocomplete="off" spellcheck="false" aria-describedby="api-hint">
  <div id="api-hint">Press Enter to open the first definition. Use the site search for tutorials and examples.</div>
  <div role="status"></div>
  <div id="api-matches"></div>
</form>

## Common definitions

| Task | Python objects | Worked example |
| --- | --- | --- |
| Set up a transfer | [`state`](#octavian.quick.state), [`two_burn_rendezvous`](#octavian.quick.two_burn_rendezvous) | [First transfer](tutorials/getting-started.md#run-a-first-transfer) |
| Plan a relative transfer | [`relative_hop`](#octavian.quick.relative_hop), [`relative_transfer_chain`](#octavian.quick.relative_transfer_chain) | [Relative motion](relative.md) |
| Load a mission file | [`load_mission`](#octavian.config.load_mission), [`mission_from_dict`](#octavian.config.mission_from_dict) | [JSON and YAML](tutorials/config-files.md) |
| Connect flight segments | [`Phase`](#octavian.phase.Phase), [`Mission`](#octavian.mission.Mission), [`links`](#octavian.links) | [Phase linking](tutorials/mission-patterns.md#pattern-4-explicit-phase-linking) |
| Define the vehicle and forces | [`Spacecraft`](#octavian.spacecraft.Spacecraft), [`Dynamics`](#octavian.models.Dynamics), [`Perturbations`](#octavian.models.Perturbations) | [Chemical transfer](examples/chemical.md) |
| Set targets and costs | [`constraints`](#octavian.constraints), [`variables`](#octavian.variables), [`objectives`](#octavian.objectives) | [Orbit raising](examples/raising.md) |
| Propagate a state | [`propagate.inertial`](#octavian.propagate.inertial), [`propagate.relative`](#octavian.propagate.relative) | [Formation drift](examples/drift.md) |
| Include Earth gravity harmonics | [`SphericalHarmonics.earth`](#octavian.gravity.SphericalHarmonics.earth) | [Gravity comparison](examples/gravity.md) |
| Solve and inspect | [`SolverOptions`](#octavian.solvers.options.SolverOptions), [`Mission.solve`](#octavian.mission.Mission.solve), [`Solution`](#octavian.results.solution.Solution) | [Plot and export](tutorials/output-files.md) |

For a name shared by several objects, type the object as well. For example,
[`solve`](#octavian.solvers.preconfigured.solve) opens the function you import from Octavian,
while [`Mission.solve`](#octavian.mission.Mission.solve) opens the method on a mission.

The definitions below come from the Python docstrings. A symbol's heading links to its
permanent address. Expand **Source code** to inspect its implementation.

## Mission and execution

::: octavian.mission

::: octavian.solvers.runner

::: octavian.results.solution

::: octavian.results.result

::: octavian.config

## Mission building blocks

::: octavian.phase

::: octavian.time

::: octavian.types

::: octavian.constraints

::: octavian.variables

See [the extension example](developer-architecture.md#add-an-objective-or-dynamics-model)
for a custom objective and dynamics model. The [layout guide](developer-architecture.md#extend-the-state-or-controls)
covers extra states, independent controls and phase continuity.

::: octavian.objectives

::: octavian.guesses

::: octavian.links

::: octavian.events

::: octavian.control

## Models

::: octavian.models

::: octavian.gravity

::: octavian.bodies.catalog

::: octavian.spacecraft

::: octavian.forces

::: octavian.dynamics

## Frames, state layouts and scaling

::: octavian.coordinates.frames

::: octavian.coordinates.layouts

::: octavian.coordinates.scaling

## Relative motion

::: octavian.relative.model

::: octavian.relative.cwh

::: octavian.relative.transforms

::: octavian.relative.elements

::: octavian.relative.propagation

::: octavian.relative.solar

## Propagation and mean elements

::: octavian.propagate

::: octavian.astro.mean_elements

## Cislunar dynamics

::: octavian.cislunar.model

::: octavian.cislunar.transforms

::: octavian.cislunar.propagation

::: octavian.cislunar.guessing

::: octavian.cislunar.dynamics

## Quick builders and specifications {#quick-builders-and-specs}

::: octavian.quick

::: octavian.conops

::: octavian.specs

::: octavian.solvers.options

::: octavian.solvers.preconfigured

## Astrodynamics helpers

::: octavian.astro.kepler

::: octavian.astro.lambert

::: octavian.astro.units

::: octavian.astro.types

::: octavian.data.ephemeris

## Output, visualization, and studies

::: octavian.exports.ephemeris

::: octavian.viz.solution

::: octavian.viz.plotly

::: octavian.viz.matplotlib

::: octavian.study
