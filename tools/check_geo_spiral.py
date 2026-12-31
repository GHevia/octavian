"""Replay the LGL7 inertial thrust controls with fixed-step RK4 and a hard throttle cap."""

import runpy
from pathlib import Path

import numpy as np


def replay(rows, mu, thrust, isp, steps):
    # Each LGL7 segment has four control nodes and shares its last node
    # with the next segment. Rows are [r(3), v(3), mass, time, control(3)].
    def derivative(state, control):
        r = state[:3]
        acceleration = -mu * r / np.linalg.norm(r) ** 3 + thrust * control / state[6]
        mass_rate = -thrust * np.linalg.norm(control) / (isp * 9.80665)
        return np.r_[state[3:6], acceleration, mass_rate]

    state = rows[0, :7].copy()
    peak = 0.0
    for start in range(0, len(rows) - 1, 3):
        segment = rows[start : start + 4]
        times = segment[:, 7]
        duration = times[-1] - times[0]
        dt = duration / steps
        coeff = np.polynomial.polynomial.polyfit((times - times[0]) / duration, segment[:, 8:], 3)
        controls = np.polynomial.polynomial.polyval(np.linspace(0, 1, 2 * steps + 1), coeff).T
        norms = np.linalg.norm(controls, axis=1, keepdims=True)
        peak = max(peak, norms.max())
        controls /= np.maximum(1.0, norms)
        for i in range(0, 2 * steps, 2):
            k1 = dt * derivative(state, controls[i])
            k2 = dt * derivative(state + k1 / 2, controls[i + 1])
            k3 = dt * derivative(state + k2 / 2, controls[i + 1])
            k4 = dt * derivative(state + k3, controls[i + 2])
            state += (k1 + 2 * k2 + 2 * k3 + k4) / 6
    error = state - rows[-1, :7]
    print(
        f"{steps} steps/segment, peak requested throttle {peak:.9f}, "
        f"position mismatch {np.linalg.norm(error[:3]):.5f} m, "
        f"velocity mismatch {np.linalg.norm(error[3:6]):.7f} m/s"
    )


if __name__ == "__main__":
    script = (
        Path(__file__).resolve().parents[1] / "examples/composable/earth_centered/11f_leo_to_geo.py"
    )
    case = runpy.run_path(str(script))
    rows = case["solution"].trajectory_guess().rows
    engine = case["spacecraft"].thrusters[0]
    for steps in (64, 128):
        replay(rows, case["MU"], engine.thrust_N, engine.isp_s, steps)
