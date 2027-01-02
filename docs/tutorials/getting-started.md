# Getting Started

Let's move a spacecraft from one circular Earth orbit to another. You'll run
a short Python script, see how much each maneuver costs, and open a 3D plot
in your browser. You can run the script as it is and explore the math afterward.

Want to see the destination first? Open the [Hohmann transfer](../examples/hohmann.md)
and select **Load interactive plot**.

## Choose one installation

**New to Python?** Follow the standard installation below. It gives this
project its own copy of Octavian and its plotting tools. You can skip both
alternative installations at the end of the page.

- **Already use Conda?** [Install the released package with Conda](#supported-conda-environment-for-asset)
  to keep Python and ASSET, the solver Octavian uses, in one environment.
- **Want the full example collection or plan to change Octavian?**
  [Install the source checkout](#developer-and-contributor-installation) with development tools.

## Standard PyPI installation

Start with **Python 3.12** on a 64-bit Windows or Linux PC. If you need
Python, use the [Windows installers](https://www.python.org/downloads/windows/)
or your Linux distribution’s package manager. The prebuilt
packages target x86-64 systems. Check [platform requirements](development-environment.md#supported-platforms)
if you're using macOS, ARM or another Python version.

Create a folder called `first-orbit` where you normally keep your work.
Open a terminal in that folder. On Windows, open the folder in File Explorer,
right-click an empty area and choose **Open in Terminal**.

A terminal is where you type commands. Run one line at a time, pressing Enter
after each line. If you see a Python prompt (`>>>`), type `exit()` first.

### Create your Python environment

Choose the commands for **your** operating system. They create a folder
called `.venv` and activate it for this terminal.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

### Install Octavian and check the solver

In the same terminal, run both lines. The first downloads
[Octavian from PyPI](https://pypi.org/project/octavian/). The `[viz]` part
includes the tools that draw the trajectory.

```bash
python -m pip install "octavian[viz]"
python -m octavian.diagnostics
```

Check that the diagnostics pass. If you see a missing library or DLL,
try the [Conda alternative](#supported-conda-environment-for-asset) in a
fresh terminal. If everything passes, **installation is finished**.
Leave this terminal open. To return another day, repeat only the activation
line in the same folder.

## Run your first transfer {#run-a-first-transfer}

[Download first_transfer.py](../assets/first_transfer.py) into the folder
open in your terminal. If the browser displays the code, use **Save as**
and keep the `.py` extension. You can also copy the code below into a
plain-text file with that name.

Run this command in the terminal.

```bash
python first_transfer.py
```

You'll see several lines of solver output. Look for the summary near the end.
The reference run took about **4,608 seconds of flight time** and used
**1,751 m/s of total Δv**. Δv is the sum of the speeds added or removed
by the two maneuvers in this example.

Open **first_transfer.html** in the same folder. Drag to rotate the view and
zoom in on the maneuver markers. Keep an internet connection for the Plotly
library used by the exported file. The [gallery view](../examples/hohmann.md)
also shows the two circular reference orbits.

## How the script works {#what-the-script-does}

The spacecraft starts 7,000 km from Earth's center and finishes 12,000 km
from the center on the opposite side. Each `state` pairs a position with a
velocity. The first burn puts the spacecraft on an elliptical path. The
second makes its orbit circular again.

```python
--8<-- "docs/assets/first_transfer.py"
```

The [two-burn helper](../api.md#octavian.quick.two_burn_rendezvous) uses
Earth-centered inertial coordinates, metres, seconds and metres per second.
The negative signs in `end` reverse both position and velocity so the
spacecraft continues to orbit in the same direction.

### Adjust the transfer

Try changing `12_000e3` to `11_000e3`, save the file, then run the same
command and refresh the plot. Compare the flight time and total Δv. Each
run writes to the same HTML file.

The first five settings below control the solve in the script. You can
also pass `solver_options` and `name` to customize the solver and output.

| Flag | Meaning |
| --- | --- |
| `mu_m3ps2` | Gravitational parameter used by dynamics and Lambert seeding. |
| `tf_bounds_s` | Lower and upper bounds on final transfer time. |
| `nsegs` | Mesh resolution for the transfer phase. Higher values give the optimizer more transcription points. |
| `lambert_grid_size` | Number of Lambert time-of-flight guesses used to seed the solve. |
| `nrevs_to_try` | Revolution counts included in the Lambert seed search. `(0,)` keeps this first example on the zero-revolution branch. |
| `solver_options` | Backend solver settings such as print level and line-search behavior. |
| `name` | Human-readable label used in summaries and plots. |

### Save a static image

To save a PNG alongside the HTML file, add this code to the end of the same script.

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

## Other installation options

Use one of these paths only if you chose it at the start.

### Supported Conda environment for ASSET

Use this path for the released package if you already have Conda.
Save [environment.yml](https://raw.githubusercontent.com/GHevia/octavian/dev/environment.yml)
in your working folder and open a fresh Conda terminal there.
This file selects Python 3.12 and ASSET and disables user-site packages.

```bash
conda env create --file environment.yml
conda activate octavian-dev
python -m pip install --no-user "octavian[viz]"
python -m octavian.diagnostics
```

The diagnostics should show ASSET loading from `octavian-dev`. Keep that
environment active and [run the first transfer](#run-a-first-transfer).

### Developer and contributor installation

Choose this path to run the examples from the repository or edit the package.
You need Git, Conda and the [native build prerequisites](spherical-harmonics.md#editable-and-source-installations).
The [development guide](development-environment.md) also covers virtual environments.

```bash
git clone https://github.com/GHevia/octavian.git
cd octavian
conda env create --file environment.yml
conda activate octavian-dev
python -m pip install --no-user -e ".[dev]"
python -m octavian.diagnostics
```

If `octavian-dev` already exists, skip the creation command. The editable
installation uses the code in this checkout. [Run the first transfer](#run-a-first-transfer)
or follow the [contribution guide](https://github.com/GHevia/octavian/blob/dev/CONTRIBUTING.md).

#### Run the JSON version {#prefer-a-literal-config-file}

In a checkout, the same mission is available as a schema-versioned JSON example:

```bash
python -m octavian.config examples/config/01_two_impulse_transfer.json
```

See [JSON And YAML Mission Files](config-files.md) for the full schema,
optional YAML installation, strict validation behavior, and guidance on when a
Python mission script is the better fit.

#### Validate a development checkout

From the repository root with the developer environment active, run these checks.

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
