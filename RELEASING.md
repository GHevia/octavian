# Releasing Octavian

The [Publish workflow](.github/workflows/publish.yml) runs on **pushes to
`dev`** and on tags matching `v*`. Merging a PR into `dev` can publish the
package through the `pypi` environment. Opening a draft PR runs checks without
starting that workflow.

## One-time setup

1. Create the `octavian` project on PyPI if it does not exist yet.
2. In PyPI, configure a trusted publisher for this GitHub repository and the `.github/workflows/publish.yml` workflow.
3. Only tag releases from the branch you treat as release-ready after CI is green.

## Release steps

1. Set a new version in `pyproject.toml` in the PR intended for release.
   Check the current `dev` version again if another release merges first.
2. Review the test results and the native wheel jobs for Linux and Windows.
3. After merge, check the **Publish** run for the merged commit. It builds
   the source distribution and native wheels, then submits them to PyPI.
4. A version tag also triggers publishing. Check the previous run before
   pushing a tag to avoid submitting the same version twice.

## Local verification

From the development environment, run the following checks before merging.

```bash
python -m pytest
python -m build
```

Install the matching wheel in a clean environment and import it from outside
the checkout. Verify that the distribution includes the compiled gravity
backend, `octavian/constraints/__init__.py`, both visualization maps and
the bundled ephemeris. The [wheel workflow](.github/workflows/native-wheels.yml)
shows the checks for each platform.
