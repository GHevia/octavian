# Getting Started

Choose one installation path. The first transfer needs the visualization
extra and a working ASSET native runtime. Python 3.12 is the version used
by the project environment.

## Standard PyPI installation

In a fresh virtual environment, install [Octavian with plotting support](https://pypi.org/project/octavian/).

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install "octavian[viz]"
python -c "import asset_asrl, octavian; print(asset_asrl.__file__)"
```

On Windows PowerShell, replace the activation command with
`.\.venv\Scripts\Activate.ps1`. If ASSET reports a missing shared library
or DLL, use the Conda environment below before solving.

## Supported Conda environment for ASSET

Download [environment.yml](https://github.com/GHevia/octavian/blob/dev/environment.yml)
or use the file in the repository root. It pins Python and ASSET and
disables packages from the user site.

```bash
conda env create --file environment.yml
conda activate octavian-dev
python -m pip install --no-user "octavian[viz]"
python -m octavian.diagnostics
```

Check that ASSET loads from the active environment. Keep it active while
running the script.

## Developer and contributor installation

Use a checkout for the repository examples, native builds or tests.
Skip environment creation if you already created `octavian-dev`.

```bash
git clone https://github.com/GHevia/octavian.git
cd octavian
conda env create --file environment.yml
conda activate octavian-dev
python -m pip install --no-user -e ".[dev]"
python -m octavian.diagnostics
```

See the [development guide](development-environment.md) for updates and
[contribution instructions](https://github.com/GHevia/octavian/blob/dev/CONTRIBUTING.md).

## Run a First Transfer

Save this complete script as `first_transfer.py`. It defines two circular
orbits in an Earth-centered inertial frame. Positions are in metres and
velocities in metres per second. The [two-burn helper](../api.md#octavian.quick.two_burn_rendezvous)
chooses the impulses and flight time.

```python
from math import sqrt

from octavian import state, two_burn_rendezvous
from octavian.viz.plotly import save_trajectory_html

mu = 3.986004418e14
r1, r2 = 7_000e3, 12_000e3
start = state([r1, 0, 0], [0, sqrt(mu / r1), 0])
end = state([-r2, 0, 0], [0, -sqrt(mu / r2), 0])
mission = two_burn_rendezvous(
    start, end, mu_m3ps2=mu,
    tf_bounds_s=(3000, 7000), nrevs_to_try=(0,),
    nsegs=60, lambert_grid_size=60,
)
sol = mission.solve()
print(sol.summary())
if not sol.ok:
    raise RuntimeError("Check the solver summary before plotting.")
save_trajectory_html(
    sol.traj, "first_transfer.html",
    maneuvers=sol.result.maneuvers, title=mission.name,
)
```

Run `python first_transfer.py` in a writable directory. Open
`first_transfer.html` in a browser and rotate the view to inspect both burns.
The [Hohmann example](../examples/hohmann.md) gives a reference duration of
about **4,608 s** and total Δv of **1,751 m/s**. The repository script also
plots the departure and arrival orbits.

## What the Script Does

The important flags are:

| Flag | Meaning |
| --- | --- |
| `mu_m3ps2` | Gravitational parameter used by dynamics and Lambert seeding. |
| `tf_bounds_s` | Lower and upper bounds on final transfer time. |
| `nsegs` | Mesh resolution for the transfer phase. Higher values give the optimizer more transcription points. |
| `lambert_grid_size` | Number of Lambert time-of-flight guesses used to seed the solve. |
| `nrevs_to_try` | Revolution counts included in the Lambert seed search. `(0,)` keeps this first example on the zero-revolution branch. |
| `solver_options` | Backend solver settings such as print level and line-search behavior. |
| `name` | Human-readable label used in summaries and plots. |

For a static image, import the Matplotlib helper just like the HTML helper:

```python
from octavian.viz.matplotlib import save_trajectory_image

save_trajectory_image(
    sol.traj,
    "traj_quick_hohmann_transfer.png",
    maneuvers=sol.result.maneuvers,
    phase_segments=sol.result.info.get("phase_segments"),
    projection="xy",
)
```

Omit `projection` for the default 3D view, choose `"xz"` or `"yz"` for another
2D plane. Import `show_trajectory` from the same module and call
`show_trajectory(sol.traj, projection="xy")` to open a desktop window.
See [Output Files And Static Plots](output-files.md) for figure customization,
JPEG output, and diagnostic panels.

## Prefer A Literal Config File?

In a checkout, the same mission is available as a schema-versioned JSON example:

```bash
python -m octavian.config examples/config/01_two_impulse_transfer.json
```

See [JSON And YAML Mission Files](config-files.md) for the full schema,
optional YAML installation, strict validation behavior, and guidance on when a
Python mission script is the better fit.

## Validate a Development Checkout

For local development:

```bash
python -m pytest -q
python -m ruff check .
python -m mkdocs build --strict
```

The example regression tests solve ASSET-backed trajectories. They are slower
than import-only tests and should be run before publishing changes that affect
solver behavior:

```bash
python -m pytest tests/test_example_regressions.py -q
```
