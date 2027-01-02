"""Check published links and ensure only one workflow deploys the site."""

import re
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parents[1]
SITE = "https://octavianastro.org/"


def test_one_pages_deployment_checks_the_canonical_site() -> None:
    workflows = ROOT / ".github" / "workflows"
    deployments = []
    uploads = []
    for workflow in workflows.glob("*.y*ml"):
        jobs = yaml.safe_load(workflow.read_text(encoding="utf-8"))["jobs"]
        for job in jobs.values():
            for step in job.get("steps", []):
                if step.get("uses", "").startswith("actions/deploy-pages@"):
                    deployments.append(job)
                if step.get("uses", "").startswith("actions/upload-pages-artifact@"):
                    uploads.append(step["with"]["path"])

    assert uploads == ["site"]
    assert len(deployments) == 1
    deploy = deployments[0]
    assert deploy["env"]["DOCS_URL"].rstrip("/") + "/" == SITE
    commands = "\n".join(step.get("run", "") for step in deploy["steps"])
    urls = set(re.findall(r'\$DOCS_URL(/[^"\s]*)', commands))
    assert {"/", "/tutorials/getting-started/"} <= urls


def test_documentation_links_work_outside_github() -> None:
    """PyPI renders README links without GitHub's repository-relative context."""
    config = yaml.safe_load((ROOT / "mkdocs.yml").read_text(encoding="utf-8"))
    assert config["site_url"] == SITE
    assert f'Documentation = "{SITE}"' in (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert f"]({SITE})" in readme
    relative_links = re.findall(r"\]\((?!https?://|#|mailto:)([^)]+)\)", readme)
    assert relative_links == []


def test_website_assets(tmp_path):
    """The site must remain usable with and without reviewed images or plots."""
    from types import SimpleNamespace

    from tools.website_plots import EXAMPLES, on_page_context

    config = SimpleNamespace(docs_dir=ROOT / "docs", repo_url="https://github.com/GHevia/octavian")
    context = {}
    on_page_context(context, config)
    for key, (script, filename) in EXAMPLES.items():
        assert (ROOT / "examples" / script).is_file()
        assert (config.docs_dir / context["missions"][key]["image"]).is_file()
        page = (config.docs_dir / "examples" / f"{key}.md").read_text(encoding="utf-8")
        assert "<!-- trajectory -->" in page
        assert script in page and filename in page

    config.docs_dir = tmp_path
    images = tmp_path / "assets/screenshots"
    images.mkdir(parents=True)
    (images / "hero.png").touch()
    (images / "family.png").touch()
    on_page_context(context, config)
    assert context["hero"] == "assets/screenshots/hero.png"
    assert context["missions"]["family"]["image"] == "assets/screenshots/family.png"
    assert context["missions"]["family"]["plot"] is None


def test_dense_preview_preserves_states_and_velocity():
    import numpy as np

    from tools.render_trajectory import dense

    # x = t^3 sampled at irregular times exercises the physical-time derivative.
    t = np.array([0.0, 1.0, 3.0])
    rows = np.zeros((3, 7))
    rows[:, 0], rows[:, 3], rows[:, 6] = t**3, 3 * t**2, t
    samples = dense(rows)
    np.testing.assert_allclose(samples[::8], rows)
    np.testing.assert_allclose(samples[:, 0], samples[:, 6] ** 3)
    np.testing.assert_allclose(samples[:, 3], 3 * samples[:, 6] ** 2)
    with pytest.raises(ValueError):
        dense(rows[::-1])


@pytest.mark.parametrize("kind", ["hero", "rendezvous"])
def test_plot_renderers_accept_feasibility_without_optimality(kind, monkeypatch):
    from types import SimpleNamespace

    import numpy as np

    from tools import render_trajectory as renderer

    rows = np.zeros((2, 7))
    rows[:, 6] = [0, 1]
    solution = SimpleNamespace(
        ok=True,
        optimality_converged=False,
        traj=rows,
        result=SimpleNamespace(maneuvers=[]),
        summary=lambda: "infeasible",
    )
    env = {"solution": solution, "mission": SimpleNamespace(name="test")}
    if kind == "rendezvous":
        env.update(
            pre_coast_traj=rows,
            post_coast_traj=rows,
            transfer_plot_traj=rows,
            plot_maneuvers=[SimpleNamespace(t_s=0)],
            plot_phase_segments=[{} for _ in range(4)],
        )
        monkeypatch.setattr(renderer, "save_relative_trajectory_html", lambda *args, **kwargs: None)
        render = renderer.relative
    else:
        from functools import partial

        monkeypatch.setattr(renderer, "save_trajectory_html", lambda *args, **kwargs: None)
        render = partial(renderer.earth_centered, kind)
    assert render(env, "test.html")
    solution.ok = False
    with pytest.raises(RuntimeError, match="infeasible"):
        render(env, "test.html")


def test_gallery_matches_the_asset_manifest():
    from tools.website_plots import EXAMPLES

    docs = ROOT / "docs"
    cards = (docs / "overrides/cards.html").read_text(encoding="utf-8")
    manifest = (docs / "publishing.md").read_text(encoding="utf-8")
    assert set(re.findall(r"^    \('([a-z]+)',", cards, re.M)) == set(EXAMPLES)
    for key, (script, filename) in EXAMPLES.items():
        assert (docs / "assets/plots" / filename).is_file()
        assert script in manifest and filename in manifest and f"{key}.svg" in manifest


def test_published_plot_uses_local_runtime(tmp_path):
    from types import SimpleNamespace

    from tools.website_plots import on_post_build

    plots = tmp_path / "assets/plots"
    plots.mkdir(parents=True)
    plot = plots / "gravity.html"
    plot.write_text(
        '<head></head><body><script src="https://cdn.plot.ly/plotly-4.min.js"></script></body>',
        encoding="utf-8",
    )
    config = SimpleNamespace(site_dir=tmp_path)
    on_post_build(config)
    content = plot.read_text(encoding="utf-8")
    assert "cdn.plot.ly" not in content
    assert "../plotly.min.js" in content and "../plot-layout.js" in content
    assert (plots.parent / "plotly.min.js").is_file()
    on_post_build(config)
    assert plot.read_text(encoding="utf-8") == content


def test_api_navigation_and_downloadable_tutorial(tmp_path):
    """Check the rendered destinations the API finder and first-run guide use."""
    import inspect
    import json
    import subprocess
    import sys

    import octavian

    pytest.importorskip("mkdocs")
    subprocess.run(
        [sys.executable, "-m", "mkdocs", "build", "--strict", "--site-dir", str(tmp_path)],
        cwd=ROOT,
        check=True,
    )
    reference = (tmp_path / "api/index.html").read_text(encoding="utf-8")
    assert 'id="api-query"' in reference and "assets/api-search.js" in reference
    # Every public class and function, including aliases, needs a real
    # destination even when mkdocstrings uses a re-exporting module.
    metadata = re.search(r'id="api-exports" type="application/json">(.*?)</script>', reference)
    assert metadata
    exports = json.loads(metadata[1])
    for name in octavian.__all__:
        obj = getattr(octavian, name)
        if inspect.isroutine(obj) or inspect.isclass(obj):
            assert name in exports.values(), name
    assert exports["octavian.quick.state"] == "state"
    assert exports["octavian.solvers.preconfigured.solve"] == "solve"
    assert exports["octavian.study.grid"] == "study_grid"
    index = json.loads((tmp_path / "search/search_index.json").read_text(encoding="utf-8"))
    locations = {item["location"] for item in index["docs"]}
    for symbol in (*exports, "octavian.phase", "octavian.mission.Mission.solve"):
        assert f'id="{symbol}" class="doc doc-heading"' in reference
        assert f"api/#{symbol}" in locations
    assert 'href="#octavian.phase.Phase"' in reference

    guide = (tmp_path / "tutorials/getting-started/index.html").read_text(encoding="utf-8")
    assert "assets/first_transfer.py" in guide and "first_transfer.html" in guide
    script = tmp_path / "assets/first_transfer.py"
    assert script.read_bytes() == (ROOT / "docs/assets/first_transfer.py").read_bytes()

    validation = (tmp_path / "validation/index.html").read_text(encoding="utf-8")
    for filename in ("check_orekit.py", "orekit-two-body.csv"):
        assert f'download="{filename}"' in validation
        assert (tmp_path / "assets" / filename).is_file()
    subprocess.run([sys.executable, str(tmp_path / "assets/check_orekit.py")], check=True)
