"""Run selected examples sequentially outside the docs build."""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLOTS = ROOT / "docs/assets/plots"
EXAMPLES = {
    "hohmann": ("quick/01_two_impulse_free_time.py", "traj_quick_hohmann_transfer.html"),
    "rendezvous": (
        "composable/relative/16_cwh_relative_rendezvous.py",
        "traj_composable_cwh_relative_rendezvous.html",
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
                [sys.executable, ROOT / "examples" / script],
                cwd=directory,
                env=dict(os.environ, PYTHONNOUSERSITE="1", PYTHONPATH=str(ROOT), MPLBACKEND="Agg"),
                check=True,
            )
            shutil.copyfile(Path(directory) / output, PLOTS / output)


def on_page_context(context, config, **kwargs):
    root = Path(config.docs_dir)
    missions = {}
    for key, (script, filename) in EXAMPLES.items():
        image = f"assets/screenshots/{key}.png"
        plot = f"assets/plots/{filename}"
        missions[key] = {
            "image": image if (root / image).exists() else image.replace(".png", ".svg"),
            "plot": plot if (root / plot).exists() else None,
            "source": f"{config.repo_url}/blob/dev/examples/{script}",
        }
    context["missions"] = missions
    hero = "assets/screenshots/hero.png"
    context["hero"] = hero if (root / hero).exists() else missions["family"]["image"]


def on_post_build(config):
    """Add responsive presentation to published copies, leaving raw exports intact."""
    for _, filename in EXAMPLES.values():
        plot = Path(config.site_dir) / "assets/plots" / filename
        if not plot.exists():
            continue
        html = plot.read_text(encoding="utf-8")
        if "plot-layout.js" in html:
            continue
        viewport = '<meta name="viewport" content="width=device-width, initial-scale=1">'
        styles = "<style>body {margin:0; overflow:hidden; background:#111}</style>"
        script = '<script src="../plot-layout.js"></script>'
        html = html.replace("</head>", viewport + styles + "</head>")
        plot.write_text(html.replace("</body>", script + "</body>"), encoding="utf-8")


if __name__ == "__main__":
    main()
