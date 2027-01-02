# Development environment

Use this guide to run the repository examples, change the source, or build
the documentation. If you just want to solve your first trajectory, use
[Getting Started](getting-started.md).

Start in the root of a [cloned checkout](getting-started.md#developer-and-contributor-installation).
Choose one environment and check the native build prerequisites before installing.

## Supported platforms

The pinned ASSET 0.5.1 wheel supports CPython 3.10 through 3.12 on:

- Linux x86_64 with glibc 2.31 or newer (Ubuntu 20.04+ is suitable).
- Windows x86_64.

macOS and ARM Linux need an ASSET wheel or a supported source-build workflow
before they can run solver-backed Octavian missions. For the compiled gravity extension, check the [Octavian wheel and CPU requirements](spherical-harmonics.md#pip-installation-and-backend-selection)
separately. For example, Octavian's Linux wheel requires glibc 2.34 or later.

## Which environment should I choose?

| Development setup | When to use it |
| --- | --- |
| [Linux virtual environment](#linux-recommended-daily-development) | A local `.venv` follows the Linux CI workflow. |
| [Conda](#windows-recommended-conda-development) | Recommended on Windows for ASSET runtime libraries. Also works on Linux and matches the gallery reproduction commands. |
| [Windows virtual environment](#windows-pip-and-virtual-environment) | Use this when your team already manages Python through the Windows launcher. |

Use one environment per checkout. Run `python -m octavian.diagnostics`
in the selected environment before solving. The checks confirm where the
native ASSET modules load from.

## Native gravity in editable installs

`pip install -e ".[dev]"` builds Octavian's C++ spherical-harmonic backend by
default. Source development requires Git and a compatible Clang toolchain;
Windows additionally requires the Visual Studio C++ tools and an x64 developer
terminal. CMake and Ninja are installed by pip's isolated build environment, and
the build fetches pinned ASSET headers automatically. There is no separate
native-package installation. See [native build setup](spherical-harmonics.md#editable-and-source-installations)
for prerequisites, offline headers, rebuilding, and the explicit Python-only option.

### Development dependency compatibility

The `dev` extra constrains `packaging` below 26 to match ASSET's Basemap
dependency. Without this constraint, pip can backtrack into old Basemap source
releases that fail to build on Python 3.12. It also keeps `pymdown-extensions`
below 12 because the Mkdocstrings renderer uses the earlier `Highlight`
constructor. These constraints apply to the documented editable development
install and CI installation commands.

## Linux virtual environment {#linux-recommended-daily-development}

From the repository root, create one local virtual environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --no-user -e ".[dev]"
python -m octavian.diagnostics
```

Once activated, use normal commands:

```bash
python examples/quick/01_two_impulse_free_time.py
python -m pytest tests -q
python -m mkdocs build --strict
```

Do not use `pip install --user`; it defeats the isolation the virtual
environment provides. To update the checkout after changing dependencies:

```bash
python -m pip install --no-user -e ".[dev]"
```

## Conda on Windows or Linux {#windows-recommended-conda-development}

The recommended Windows environment is named `octavian-dev`. It keeps Python,
ASSET, the OpenMP runtime, Octavian, and development tools in one isolated
prefix.

### Create the environment

From the repository root:

```powershell
conda env create --file environment.yml
conda run --name octavian-dev python -m pip install --no-user -e ".[dev]"
conda run --name octavian-dev pre-commit install
conda run --name octavian-dev python -m octavian.diagnostics
```

The first command installs Python and ASSET. The second adds Octavian and the development tools.

| Layer | Package source | Purpose |
| --- | --- | --- |
| Python runtime | conda-forge | Isolated CPython 3.12 and platform runtime libraries. |
| ASSET | pinned PyPI wheel | Native optimal-control extension and its OpenMP runtime. |
| Octavian core | this checkout | Mission, astrodynamics, solver, and ephemeris code. |
| Development tools | `.[dev]` | Tests, docs, linting, build, YAML, and visualization support. |

`environment.yml` sets `PYTHONNOUSERSITE=1`. The diagnostic command verifies
that both `asset` and `asset_asrl` load from the active conda prefix, not from a
global `%APPDATA%` package directory. It exits nonzero if the environment is
not self-contained.

### Daily use

For one command, use `conda run`:

```powershell
conda run --name octavian-dev python -m pytest tests -q
conda run --name octavian-dev python examples/composable/earth_centered/08_chemical_burn_j2.py
conda run --name octavian-dev python -m mkdocs build --strict
```

For an interactive shell, activate the environment once:

```powershell
conda activate octavian-dev
python -m octavian.diagnostics
python -m pytest tests -q
```

Update an existing environment after changing `environment.yml` or the project
dependencies:

```powershell
conda env update --name octavian-dev --file environment.yml --prune
conda run --name octavian-dev python -m pip install --no-user -e ".[dev]"
```

## Windows virtual environment {#windows-pip-and-virtual-environment}

Use this option when you already manage Python with the standard library and
want each checkout to keep its environment in `.venv`:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install --no-user -e ".[dev]"
python -m octavian.diagnostics
```

After activation, use normal commands such as
`python examples/quick/01_two_impulse_free_time.py`. Do not combine this
virtual environment with conda, and do not use `pip install --user`.

On Windows, ASSET's pip wheel installs its OpenMP DLL under
`.venv\Library\bin`. When Octavian starts, it adds that directory to its own
DLL search path when present. This is a process-local adjustment: it does not
modify the system `PATH` or affect unrelated Python projects. The diagnostic
command verifies this route before solving a mission.

## Keep environments separate {#environment-rule-of-thumb}

Use one environment per repository or project:

- Use a standard `.venv` for pure-Python projects.
- Use a named conda environment when a project needs native libraries, compiled
  extensions, GPU tooling, or platform DLLs.
- Do not install project dependencies with `--user`.
- Do not nest a `.venv` inside conda.
- Keep the base conda environment for conda itself, not project dependencies.

If `python -m octavian.diagnostics` reports a missing DLL, do not copy DLLs into
the repository or modify system-wide `PATH`. Recreate `octavian-dev` from
`environment.yml` and verify the diagnostic report before solving a mission.

## Dependency tiers

The editable `.[dev]` installation above includes the optional tools.
For users installing a release, these commands show the available choices.

```powershell
# Solver and astrodynamics only.
python -m pip install octavian

# Add Plotly HTML and Matplotlib image/GUI visualization.
python -m pip install "octavian[viz]"

# Add YAML support. JSON is included in the core package.
python -m pip install "octavian[yaml]"
```

ASSET currently brings several scientific packages transitively. Octavian still
declares NumPy and SpiceyPy directly because its public astrodynamics and
ephemeris modules import them. Matplotlib, Plotly, and Pillow are optional
because only visualization helpers need them.

## Cross-platform validation

GitHub Actions runs the full test suite on Linux for Python 3.10, 3.11, and
3.12. It also creates a Windows Python 3.12 virtual environment, verifies the
native ASSET import, and runs the full suite there. A separate Windows Conda
job verifies the project-owned `octavian-dev` environment. This keeps Linux
development and Windows compatibility continuously tested without requiring
every contributor to maintain both machines.
