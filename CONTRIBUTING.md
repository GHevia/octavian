# Contributing to Octavian

Start from `dev`. The [architecture and test map](docs/developer-architecture.md)
pairs common changes with their implementation and the first test to run.
For a working script, browse the [example index](examples/README.md).

## Run a first case

Follow the [environment guide](docs/tutorials/development-environment.md) for
the compiler and ASSET prerequisites. From an activated Linux virtual environment
or Windows development environment, run the following commands in the repository
root.

```bash
python -m pip install --no-user -e ".[dev]"
python -m octavian.diagnostics
python -m pytest tests/test_runner.py tests/test_rendezvous_boundaries.py
```

To read a solve end to end, open `examples/quick/01_two_impulse_free_time.py`,
then follow `Mission.solve()` into `octavian/solvers/runner.py`. Try the same mission with
`constraints.min_radius(6_500_000)` on the transfer phase. Inspect the extra
declaration in `mission.phases` before solving. Both cases go through
`octavian/solvers/composable.py` and `octavian/compiler/mission.py`. Follow
[the example trace](docs/developer-architecture.md#follow-a-solve-from-an-example)
to see exactly where constraints, dynamics and objectives reach ASSET.

## Work on one behavior

- Give a public input a declaration in the mission API. Keep its units and
  reference frame visible in the name or docstring.
- Resolve defaults on copies and check compatibility before invoking ASSET.
  Exercise the public entry point in a test that would fail if the runner
  dropped a declaration during seed selection.
- Keep numerical equations with their model. Reuse named layout groups when
  reading solver rows. Time follows the state columns and precedes controls.
- Use a straightforward loop or a named intermediate value when several
  conditions decide a physical outcome. Explain the reason for tolerances,
  fallbacks and frame changes next to the calculation.
- Keep result extraction separate from plots and file output. Add a solved
  example for behavior a mission author can observe.

If two changes touch the same solver, separate code movement from changes in
numerical behavior. Describe the input and the expected output in the PR so
another contributor can reproduce the result.

## Check the change

Identify the behavior a test protects and the mistake that would make it
fail. Prefer a known solution, physical invariant or user-visible result.
For example, compare the reported burn vector with the velocity change at
the phase boundary. Extend an existing case when only the input changes.
Use the real example runner for tutorials and reserve mocks for behavior
that is difficult to trigger reliably, such as a mesh failure.

Choose focused tests from the architecture map while iterating. Before
submitting changes that cross modules, run the project checks.

```bash
python -m ruff check .
python -m pytest
python -m mkdocs build --strict
```

The full suite runs the executable examples in temporary directories. For
package changes, also run `python -m build` and verify that the installed wheel
works outside the checkout. Keep generated figures and trial archives out of
the diff.

Target the PR at `dev`. Include what changed, the tests you ran and any
environment limitations. Check [the release guide](RELEASING.md) when a
merge should publish a package.
