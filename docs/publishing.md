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
the family view. The rendezvous preview uses an oblique projection of all three RIC coordinates. In Earth-centered plots the blue disk is
drawn at a radius of 6,378,137 m using the same scale as the trajectories.

| PNG | Source under `examples/` | Placement | Suggested view | Pixels | HTML under `docs/assets/plots/` |
| --- | --- | --- | --- | --- | --- |
| `hero.png` | `composable/earth_centered/11f_leo_to_geo.py` | Home hero and showcase | ECI XY with Earth and both endpoints | 1920 × 1200 | `traj_leo_to_geo.html` |
| `hohmann.png` | `quick/01_two_impulse_free_time.py` | Python example, card and showcase | ECI XY, both circular references | 1280 × 800 | `traj_quick_hohmann_transfer.html` |
| `raising.png` | `composable/earth_centered/11_low_thrust_orbit_raise.py` | Card and showcase | ECI XY, full spiral | 1280 × 800 | `traj_composable_low_thrust_orbit_raise.html` |
| `rendezvous.png` | `composable/relative/23_safety_ellipse_transfer.py` | Showcase | Oblique 3D, both ellipses and chief visible | 1280 × 800 | `traj_safety_ellipse_transfer.html` |
| `family.png` | `composable/cislunar/34_jacobi_targeted_periodic_orbit_family.py` | Card and showcase | Synodic XY around L1 | 1280 × 800 | `traj_L1_periodic_orbit_family.html` |

The rendezvous card uses `rendezvous-card.svg`, a perspective view from near
the arrival ellipse. The closer ellipse appears larger in this view. Use the
showcase projection for an equal-scale comparison. Regenerating the
rendezvous example updates both views from the same RIC history.

## Refresh trajectory plots

From the repository root with the [development environment](tutorials/development-environment.md)
installed, choose one or more missions. The family script solves 121 targets.

```bash
conda run -n octavian-dev python tools/website_plots.py hero hohmann raising rendezvous family
python -m mkdocs build --strict
```

The script runs each example in a temporary directory. The renderer in
`tools/render_trajectory.py` uses Octavian’s Plotly exporters and writes
the corresponding SVGs from the same histories. It replaces selected HTML
and SVG files, leaving reviewed PNGs alone. Check the summary against the
showcase values after regenerating. The published runs used ASSET 0.5.1.

The renderer adds eight display intervals per sampled interval using cubic
Hermite interpolation of position and velocity in physical time. It keeps
the original nodes and avoids interpolation across impulsive burns. This
smooths the curves without changing the solution. For example 11 the
renderer also **solves again** on 800 LGL7 segments. See the
[LEO to GEO check](examples/hero.md#check-the-trajectory-independently)
for independent propagation of the homepage example.

MkDocs imports the hooks in `tools/website_plots.py` without running the
examples. They select previews and add mobile sizing and `assets/plot-layout.js`
to the built copies of the raw HTML exports. Plotly loads from its CDN.
The static view remains available if WebGL or the network is unavailable.

The home, gallery and showcase templates in `docs/overrides/` share `cards.html`
and `docs/assets/site.css`. Keep the trajectory comment in each showcase
where the iframe belongs. `docs/assets/plots.js` enables full screen where
supported. Open a showcase at phone and desktop widths after updating a plot.
