"""Render one website example in a temporary directory, outside MkDocs."""

import runpy
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from octavian.viz.constants import EARTH_RADIUS_M
from octavian.viz.plotly import (
    save_cr3bp_trajectory_html,
    save_relative_trajectory_html,
    save_trajectory_html,
)

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs/assets"
CYAN = "#64e2fa"
GOLD = "#ffbc65"
GREEN = "#66e3ae"


def dense(rows, subdivisions=8):
    """Cubic Hermite display samples using physical time and velocity, retaining nodes."""
    p, v, t = rows[:, :3], rows[:, 3:6], rows[:, 6]
    dt = np.diff(t)[:, None, None]
    if np.any(dt <= 0):
        raise ValueError("Interpolate only continuous, increasing time histories")
    u = np.arange(subdivisions)[None, :, None] / subdivisions
    delta = np.diff(p, axis=0)[:, None]
    a = v[:-1, None] * dt
    b = 3 * delta - 2 * a - v[1:, None] * dt
    c = a + v[1:, None] * dt - 2 * delta
    pos = p[:-1, None] + u * (a + u * (b + u * c))
    vel = (a + u * (2 * b + 3 * u * c)) / dt
    samples = np.concatenate((pos, vel, t[:-1, None, None] + u * dt), axis=2)
    return np.vstack((samples.reshape(-1, 7), rows[-1, :7]))


def earth_centered(key, env, output):
    solution = env["solution"]
    if key == "raising":
        # Refine example 11 for the website without changing the quick-running tutorial.
        mission = env["mission"]
        options = replace(mission.solver_options, transcription_mode="LGL7")
        solution = replace(mission, mesh_nsegs_transfer=800, solver_options=options).solve()
        print("Website mesh:", solution.summary())
    if not solution.ok or not solution.optimality_converged:
        raise RuntimeError(solution.summary())
    path = dense(solution.traj)
    references = env.get("reference_trajectories", [])
    save_trajectory_html(
        path,
        output,
        maneuvers=solution.result.maneuvers,
        reference_trajectories=references,
        phase_segments=[
            dict(name="Transfer", t_start_s=path[0, 6], t_end_s=path[-1, 6], color=CYAN)
        ],
        title=env["mission"].name,
        use_earth_texture=key != "hero",
    )
    return [(ref["traj"], ref["color"]) for ref in references] + [(path, CYAN)]


def relative(env, output):
    # Keep impulse boundaries intact. Only densify the smooth surrounding coasts.
    if not env["solution"].optimality_converged:
        raise RuntimeError(env["solution"].summary())
    before = dense(env["pre_coast_traj"])
    after = dense(env["post_coast_traj"])
    transfer = env["transfer_plot_traj"]
    split = env["plot_maneuvers"][0].t_s
    departure = np.vstack((before[:-1], transfer[transfer[:, 6] <= split + 1e-6]))
    arc = transfer[transfer[:, 6] >= split - 1e-6]
    names = ["Departure ellipse", "Initial coast", "Transfer", "Arrival ellipse"]
    for segment, name, color in zip(
        env["plot_phase_segments"], names, [GOLD, GOLD, CYAN, GREEN], strict=True
    ):
        segment.update(name=name, color=color)
    save_relative_trajectory_html(
        np.vstack((before[:-1], transfer, after[1:])),
        output,
        maneuvers=env["plot_maneuvers"],
        phase_segments=env["plot_phase_segments"],
        title="Safety-ellipse transfer in the chief frame",
    )
    return [(departure, GOLD), (arc, CYAN), (after, GREEN)]


def family(env, output):
    traces = [dict(member, traj=dense(member["traj"])) for member in env["family"]]
    save_cr3bp_trajectory_html(
        traces[0]["traj"],
        output,
        system=env["system"],
        dimensional=False,
        lagrange_point_names=("L1",),
        title=env["last_mission"].name,
        reference_trajectories=traces[1:],
    )
    return [
        (trace["traj"], f"rgb({55 + 7 * i},{105 + 15 * i},245)") for i, trace in enumerate(traces)
    ]


def preview(key, curves, *, card=False):
    """Orthographic previews, with a perspective close-up for the rendezvous card."""
    earth = key in {"raising", "hohmann", "hero"}
    points = [rows[:, :2] if earth else rows[:, [1, 0]] for rows, _ in curves]
    if card:
        # A pinhole camera near the arrival ellipse brings both coasts into view.
        # Positions and the camera are in chief-centered RIC metres.
        eye = np.array([1000.0, 100.0, 0.0])
        forward = np.array([0.0, -1700.0, 0.0]) - eye
        forward /= np.linalg.norm(forward)
        up = np.array([0.0, 0.0, 1.0])
        axes = np.column_stack((np.cross(forward, up), up))

        def perspective(position):
            offset = position - eye
            depth = offset @ forward
            if np.any(depth <= 0):
                raise ValueError("Safety-ellipse trajectory behind the card camera")
            return (offset @ axes) / depth[..., None]

        points = [perspective(rows[:, :3]) for rows, _ in curves]
    elif key == "rendezvous":
        # Look obliquely across the orbital plane so cross-track motion is visible.
        eye = np.array([0.65, 0.5, -1.0])
        horizontal = np.cross([1, 0, 0], eye)
        horizontal /= np.linalg.norm(horizontal)
        vertical = np.cross(eye / np.linalg.norm(eye), horizontal)
        camera = np.column_stack((horizontal, vertical))
        points = [rows[:, :3] @ camera for rows, _ in curves]
    origin = perspective(np.zeros(3)) if card else np.zeros(2)
    bounds = np.vstack([*points, origin] if key == "rendezvous" else points)
    center = (bounds.max(0) + bounds.min(0)) / 2
    scale = min(850 / np.ptp(bounds[:, 0]), 524 / np.ptp(bounds[:, 1]))

    def project(p):
        return (p - center) * [scale, -scale] + [480, 300]

    x, y = project(origin)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 600" fill="none">']
    if earth:
        svg.extend(
            [
                '<defs><radialGradient id="earth" cx="32%" cy="27%" r="76%">'
                '<stop stop-color="#4896d4"/><stop offset=".58" stop-color="#1a559f"/>'
                '<stop offset="1" stop-color="#0b2548"/></radialGradient></defs>',
                f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{EARTH_RADIUS_M * scale:.2f}" fill="url(#earth)" stroke="#87c9fa"/>',
            ]
        )
    for p, (_, color) in zip(points, curves, strict=True):
        coords = project(p)
        pairs = " ".join(f"{a:.2f},{b:.2f}" for a, b in coords)
        width = {"raising": 1.15, "family": 2.5, "rendezvous": 5}.get(key, 3.4)
        svg.append(
            f'<polyline points="{pairs}" stroke="{color}" stroke-width="{width}" stroke-linejoin="round"/>'
        )
        if color == CYAN:
            for a, b in coords[[0, -1]]:
                svg.append(f'<circle cx="{a:.2f}" cy="{b:.2f}" r="6" fill="white"/>')
    if key == "rendezvous":
        svg.append(
            f'<circle cx="{x}" cy="{y}" r="15" fill="white" stroke="#699ed9" stroke-width="4"/>'
        )
    svg.append("</svg>")
    filename = f"{key}-card.svg" if card else f"{key}.svg"
    (ASSETS / "screenshots" / filename).write_text("\n".join(svg) + "\n", encoding="utf-8")


def main(key, script, output):
    env = runpy.run_path(str(ROOT / "examples" / script))
    if key == "family":
        curves = family(env, output)
    elif key == "rendezvous":
        curves = relative(env, output)
    else:
        curves = earth_centered(key, env, output)
    preview(key, curves)
    if key == "rendezvous":
        preview(key, curves, card=True)
    (ASSETS / "plots" / output).write_bytes(Path(output).read_bytes())


if __name__ == "__main__":
    main(*sys.argv[1:])
