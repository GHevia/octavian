# Octavian

Octavian is a Python toolkit for astrodynamics and trajectory optimization.
You describe the spacecraft, forces, maneuvers and targets in a mission
script. Octavian translates those choices into a numerical problem for
ASSET. You can inspect the solution in Python, plot the flight or export
an ephemeris. For a trajectory with a known starting state and no decisions
to optimize, you can propagate it directly.

## Mission design capabilities {#what-octavian-covers-today}

- Two-impulse rendezvous and transfer design.
- Optional precoast phases before impulsive transfers.
- Composable coast phases with continuous or impulsive links.
- Terminal state, terminal delta-v, minimum-radius, absolute/relative
  orbital-element, RIC-component, safety, solar-geometry, and periodic-state
  constraints.
- Finite chemical and low-thrust phases with mass depletion, frame-aware
  thrust directions, and kinematic Euler-angle controls.
- J2, EGM2008 spherical harmonics, Sun/Moon gravity, exponential drag, and cannonball SRP in inertial and
  exact relative dynamics.
- CWH, nonlinear RIC, coupled chief/deputy, relative-element, and CR3BP
  propagation through one analysis namespace.
- Canonical/dimensional CR3BP propagation, periodic-orbit correction,
  impulsive inter-orbit transfers, and inertial perturbed-model handoff.
- Plotly HTML trajectory and frame-aware time-series diagnostics with maneuver
  markers.
- STK, CCSDS OEM, SPICE BSP/SPK, and CSV trajectory output.

## Documentation map

### Learn the workflow

- [Getting Started](tutorials/getting-started.md) covers installation, ASSET, and the basic mission workflow.
- [Concepts](concepts.md) explains the mission, phase, constraint, variable, link, and solution model.
- [Feature Guide](feature-guide.md) maps common needs to APIs, tutorials, and executable examples.
- [Mission Patterns](tutorials/mission-patterns.md) shows how to link coasts, burns and targets.
- [JSON and YAML missions](tutorials/config-files.md) documents the optional declarative config interface.

### Adapt an example

- [Quick API examples](examples/quick.md) cover the high-level helper scripts.
- [Composable API examples](examples/composable.md) cover each lower-level mission-building example.
- [Example Capability Index](examples/capabilities.md) maps design tasks across every regime to executable scripts.
- [Analysis Propagation](tutorials/propagation.md) collects two-body, relative, ROE, and CR3BP propagators.
- [Cislunar Design Guide](examples/cislunar.md) builds from CR3BP propagation through periodic orbits, transfers, and perturbed-model recapture.
- [Output and visualization](tutorials/output-files.md) covers ephemeris files, Matplotlib images, desktop windows and frame-aware plotting.
- [API Reference](api.md) lets you search for a class, function, method or module by name.

### Develop and maintain Octavian

- [Development Environment](tutorials/development-environment.md) gives the supported isolated ASSET setup.
- [Developer Architecture](developer-architecture.md) traces a mission through the compiler, solver and result extraction.
- [Project Principles](project-principles.md) explains the design philosophy behind the API.
- [Release Notes](release-notes.md) explain what changed and how to upgrade existing mission scripts.
- [GitHub Pages](publishing.md) explains how this site is deployed.

[Validation and limitations](validation.md) explains which checks support the numerical results.

Copy a script from `examples/` and edit the inputs near the top. The solve
and output commands follow the mission definition.

## Preview the documentation {#local-docs}

From the root of a development checkout, run the preview and build commands separately.

```bash
python -m pip install -e ".[dev]"
python -m mkdocs serve
python -m mkdocs build --strict
```
