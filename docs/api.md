# API Reference

Start with a [complete transfer](tutorials/getting-started.md#run-a-first-transfer), [mission concepts](concepts.md) or the [example gallery](examples/index.md).

The API reference is generated from source docstrings with `mkdocstrings`.

## Mission And Execution

::: octavian.mission

::: octavian.solvers.runner

::: octavian.results.solution

::: octavian.results.result

::: octavian.config

## Mission Building Blocks

::: octavian.phase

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

::: octavian.coordinates.frames

::: octavian.coordinates.layouts

::: octavian.coordinates.scaling

::: octavian.relative.cwh

::: octavian.relative.transforms

::: octavian.relative.elements

::: octavian.relative.propagation

::: octavian.relative.solar

::: octavian.propagate

::: octavian.astro.mean_elements

::: octavian.cislunar.model

::: octavian.cislunar.transforms

::: octavian.cislunar.propagation

::: octavian.cislunar.guessing

::: octavian.cislunar.dynamics

## Quick Builders And Specs

::: octavian.quick

::: octavian.conops

::: octavian.specs

::: octavian.solvers.options

::: octavian.solvers.preconfigured

## Astrodynamics Helpers

::: octavian.astro.kepler

::: octavian.astro.lambert

::: octavian.astro.units

::: octavian.astro.types

::: octavian.data.ephemeris

## Output, Visualization, And Studies

::: octavian.exports.ephemeris

::: octavian.viz.solution

::: octavian.viz.plotly

::: octavian.viz.matplotlib

::: octavian.study
