# Publishing With GitHub Pages

This repository has one GitHub Actions workflow, `.github/workflows/docs.yml`,
for publishing the MkDocs site to GitHub Pages from `dev`. Do not add another
Pages deployment workflow: a second deployment can overwrite the MkDocs site
with a different artifact even when both workflow runs report success.

The site uses the `material` MkDocs theme. Validate theme changes locally
with `python -m mkdocs build --strict`; this catches broken navigation,
mkdocstrings failures, and missing pages.

## One-Time Repository Setting

In GitHub:

1. Open repository settings.
2. Go to **Pages**.
3. Set **Source** to **GitHub Actions**.

After that setting is enabled, pushes to `dev` publish the site automatically.
The workflow verifies the public home and getting-started URLs after every
deployment, including retries for the short Pages propagation delay.

## Manual Publish

The docs workflow also supports manual runs:

1. Open the **Actions** tab.
2. Select **Docs**.
3. Choose **Run workflow**.

## Local Verification

Before merging docs changes:

```bash
pip install -e ".[dev]"
python -m mkdocs build
```

For a local browser preview:

```bash
python -m mkdocs serve
```

## Published URL

The configured site URL is:

```text
https://octavianastro.org/
```

## Troubleshooting A 404

GitHub Pages can return a "site not found" page even when the docs build
locally. Check these causes:

- The docs PR has not been merged to `dev`, so the Pages workflow has not run
  from the publishing branch yet.
- Repository settings still use a branch source instead of **GitHub Actions**.
- The `Docs` workflow failed, is still queued, or failed its public URL check.
- Another workflow contains `actions/deploy-pages` and replaced the MkDocs
  artifact. There must be exactly one Pages deployment workflow.
- The repository is private or the plan/settings do not allow public Pages for
  the repo.
- The Pages deployment was disabled or replaced when the source changed from a
  previous branch-based Pages setup to GitHub Actions.
- DNS and Pages caches can lag for a few minutes after the first successful
  deployment.

Check **Actions > Docs** first. A successful run now proves both the MkDocs
build and the public URLs. If no deployment exists, enable **Settings > Pages >
Source: GitHub Actions** and run the workflow manually.

## Website asset manifest

Save reviewed PNGs in `docs/assets/screenshots/`. Keep the entire trajectory
inside the frame and use an 8:5 canvas. The next build uses each PNG in
place of its lightweight SVG preview. The previews project the XY samples
from the corresponding Plotly traces at equal scale, with Y horizontal in
the family and rendezvous views. They omit planet surfaces and annotations.

| PNG | Source under `examples/` | Placement | Suggested view | Pixels | HTML under `docs/assets/plots/` |
| --- | --- | --- | --- | --- | --- |
| `hero.png` | `composable/cislunar/34_jacobi_targeted_periodic_orbit_family.py` | Home hero | Synodic XY, crop around L1, wide axis horizontal | 1920 × 1200 | `traj_L1_periodic_orbit_family.html` |
| `hohmann.png` | `quick/01_two_impulse_free_time.py` | Python example, card and showcase | ECI XY, both circular references | 1280 × 800 | `traj_quick_hohmann_transfer.html` |
| `raising.png` | `composable/earth_centered/11_low_thrust_orbit_raise.py` | Card and showcase | ECI XY, full spiral | 1280 × 800 | `traj_composable_low_thrust_orbit_raise.html` |
| `rendezvous.png` | `composable/relative/16_cwh_relative_rendezvous.py` | Card and showcase | In-track horizontal, radial vertical | 1280 × 800 | `traj_composable_cwh_relative_rendezvous.html` |
| `family.png` | `composable/cislunar/34_jacobi_targeted_periodic_orbit_family.py` | Card, showcase and alternate hero | Synodic XY around L1 | 1280 × 800 | `traj_L1_periodic_orbit_family.html` |

## Refresh trajectory plots

From the repository root with the [development environment](tutorials/development-environment.md)
installed, choose one or more missions. The family script solves 121 targets.

```bash
conda run -n octavian-dev python tools/website_plots.py hohmann raising rendezvous family
python -m mkdocs build --strict
```

The script runs each example in a temporary directory and replaces only the
selected HTML files. Review the solver output against the corresponding
showcase results, then refresh the PNGs if the trajectories changed. The
published results were recorded with ASSET 0.5.1 on commit
[2b33e2b](https://github.com/GHevia/octavian/commit/2b33e2b).

MkDocs imports the hooks in `tools/website_plots.py` without running the
examples. They select previews and add mobile sizing and `assets/plot-layout.js`
to the built copies of the raw HTML exports. Plotly loads from its CDN.
The static view remains available if WebGL or the network is unavailable.

The home, gallery and showcase templates in `overrides/` share `cards.html`
and `docs/assets/site.css`. Keep the trajectory comment in each showcase
where the iframe belongs. `docs/assets/plots.js` enables full screen where
supported. Open a showcase at phone and desktop widths after updating a plot.
