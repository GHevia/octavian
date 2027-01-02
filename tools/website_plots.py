"""Run selected examples sequentially outside the docs build."""

import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 development environment
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]
PLOTS = ROOT / "docs/assets/plots"
EXAMPLES = {
    "chemical": (
        "composable/earth_centered/08_chemical_burn_j2.py",
        "traj_composable_chemical_burn_j2.html",
    ),
    "waypoint": (
        "composable/relative/25_relative_three_burn_transfer.py",
        "traj_composable_relative_three_burn.html",
    ),
    "libration": (
        "composable/cislunar/31_periodic_orbit_transfer.py",
        "traj_L1_to_L2_periodic_orbits.html",
    ),
    "drift": (
        "composable/relative/26_perturbed_relative_element_propagation.py",
        "traj_perturbed_relative_elements.html",
    ),
    "gravity": ("composable/earth_centered/15_spherical_harmonics.py", "gravity.html"),
    "trade": ("quick/03_time_tradeoff.py", "trade.html"),
    "hero": ("composable/earth_centered/11f_leo_to_geo.py", "traj_leo_to_geo.html"),
    "hohmann": ("quick/01_two_impulse_free_time.py", "traj_quick_hohmann_transfer.html"),
    "rendezvous": (
        "composable/relative/23_safety_ellipse_transfer.py",
        "traj_safety_ellipse_transfer.html",
    ),
    "raising": (
        "composable/earth_centered/11_low_thrust_orbit_raise.py",
        "traj_composable_low_thrust_orbit_raise.html",
    ),
    "family": (
        "composable/cislunar/34_jacobi_targeted_periodic_orbit_family.py",
        "traj_L1_periodic_orbit_family.html",
    ),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("missions", nargs="+", choices=EXAMPLES)
    args = parser.parse_args()
    PLOTS.mkdir(parents=True, exist_ok=True)
    for key in args.missions:
        script, output = EXAMPLES[key]
        with tempfile.TemporaryDirectory() as directory:
            subprocess.run(
                [sys.executable, ROOT / "tools/render_trajectory.py", key, script, output],
                cwd=directory,
                env=dict(os.environ, PYTHONNOUSERSITE="1", PYTHONPATH=str(ROOT), MPLBACKEND="Agg"),
                check=True,
            )


def on_page_context(context, config, **kwargs):
    root = Path(config.docs_dir)
    missions = {}
    for key, (script, filename) in EXAMPLES.items():
        image = f"assets/screenshots/{key}.png"
        card = f"assets/screenshots/{key}-card.svg"
        plot = f"assets/plots/{filename}"
        missions[key] = {
            "image": image if (root / image).exists() else image.replace(".png", ".svg"),
            "card": card if (root / card).exists() else None,
            "plot": plot if (root / plot).exists() else None,
            "source": f"{config.repo_url}/blob/dev/examples/{script}",
        }
    context["project"] = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    context["missions"] = missions
    context["hero"] = missions["hero"]["image"]


def on_post_build(config):
    """Add responsive presentation to published copies, leaving raw exports intact."""
    from plotly.offline import get_plotlyjs

    # Serve one cached runtime across all figures, including offline previews.
    (Path(config.site_dir) / "assets/plotly.min.js").write_text(get_plotlyjs(), encoding="utf-8")
    for _, filename in EXAMPLES.values():
        plot = Path(config.site_dir) / "assets/plots" / filename
        if not plot.exists():
            continue
        html = plot.read_text(encoding="utf-8")
        if "plot-layout.js" in html:
            continue
        html = re.sub(
            r'<script [^>]*src="https://cdn.plot.ly/plotly-[^"]+"[^>]*></script>',
            '<script src="../plotly.min.js"></script>',
            html,
        )
        viewport = '<meta name="viewport" content="width=device-width, initial-scale=1">'
        styles = "<style>body {margin:0; background:#090a0c}</style>"
        script = '<script src="../plot-layout.js"></script>'
        html = html.replace("</head>", viewport + styles + "</head>")
        plot.write_text(html.replace("</body>", script + "</body>"), encoding="utf-8")


if __name__ == "__main__":
    main()
