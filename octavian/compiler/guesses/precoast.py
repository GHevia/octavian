"""Shared departure-time search for a coast followed by an impulsive transfer."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ...astro.kepler import estimate_orbital_period_s, kepler_dense_guess, propagate_cartesian_rv
from ...astro.lambert import LambertSeed, flight_time_grid, select_lambert_seed_at_times
from ...specs import BoundaryState


@dataclass(frozen=True, slots=True)
class PrecoastGuess:
    """Two dense phase histories and the Lambert branch used to seed them."""

    coast: list[np.ndarray]
    transfer: list[np.ndarray]
    departure_s: float
    lambert: LambertSeed | None


def _transfer_times(
    earliest_s: float,
    latest_s: float,
    grid_size: int,
    duration_bounds_s: tuple[float, float] | None,
) -> np.ndarray:
    """Keep feasible Lambert samples when a phase also limits its duration.

    Rescaling the whole grid can switch the optimizer to another local minimum
    even when the best original seed is feasible. Only resample if the allowed
    interval is too narrow to retain two samples.
    """
    times = flight_time_grid(earliest_s, latest_s, grid_size)
    if duration_bounds_s is None:
        return times
    lower = max(earliest_s, duration_bounds_s[0])
    upper = min(latest_s, duration_bounds_s[1])
    if lower > upper:
        return np.empty(0)
    feasible = times[(times >= lower) & (times <= upper)]
    if len(feasible) < 2:
        return flight_time_grid(lower, upper, grid_size)
    return feasible


def build_precoast_guess(
    initial: BoundaryState,
    target: BoundaryState,
    *,
    mu_m3ps2: float,
    coast_bounds_s: tuple[float, float],
    final_bounds_s: tuple[float, float],
    min_coast_s: float,
    min_transfer_s: float,
    coast_segments: int,
    transfer_segments: int,
    precoast_grid_size: int,
    lambert_grid_size: int,
    nrevs_to_try: Sequence[int],
    limit_precoast_to_one_period: bool,
    transfer_duration_s: tuple[float, float] | None = None,
) -> PrecoastGuess:
    """Search only departures that leave time for a positive transfer.

    The final bounds describe elapsed mission time. A phase can also specify
    duration bounds relative to departure. Intersect the two for each candidate.
    """
    if not all(np.isfinite(dt) and dt > 0 for dt in (min_coast_s, min_transfer_s)):
        raise ValueError("Minimum precoast and transfer durations must be finite and positive")
    earliest_finish, latest_finish = final_bounds_s
    required_transfer_s = min_transfer_s
    max_transfer_s = latest_finish
    if transfer_duration_s is not None:
        required_transfer_s = max(min_transfer_s, transfer_duration_s[0])
        max_transfer_s = transfer_duration_s[1]
    earliest = max(coast_bounds_s[0], min_coast_s, earliest_finish - max_transfer_s)
    latest = min(coast_bounds_s[1], latest_finish - required_transfer_s)
    if latest < earliest or max_transfer_s < required_transfer_s:
        raise ValueError(
            "Time bounds leave no room for the minimum precoast and transfer durations"
        )

    if limit_precoast_to_one_period:
        period = estimate_orbital_period_s(initial.r_m, initial.v_mps, mu_m3ps2)
        if period is not None and latest - earliest > 1.5 * period:
            latest = earliest + period

    initial_rv = np.hstack([initial.r_m, initial.v_mps])
    best = None
    departure_s = 0.5 * (earliest + latest)
    for candidate in np.linspace(earliest, latest, max(2, int(precoast_grid_size))):
        duration_min = max(min_transfer_s, earliest_finish - candidate)
        duration_max = latest_finish - candidate
        if duration_max < duration_min:
            continue
        times = _transfer_times(duration_min, duration_max, lambert_grid_size, transfer_duration_s)
        if times.size == 0:
            continue
        try:
            state = propagate_cartesian_rv(initial_rv, float(candidate), mu_m3ps2)
        except (RuntimeError, ValueError, ArithmeticError):
            continue
        try:
            seed = select_lambert_seed_at_times(
                r0_m=state[:3],
                rf_m=target.r_m,
                v0_mps=state[3:6],
                vf_mps=target.v_mps,
                mu_m3ps2=mu_m3ps2,
                times_s=times,
                nrevs=tuple(nrevs_to_try),
            )
        except RuntimeError:
            # A singular departure can have no finite Lambert branch.
            continue
        if best is None or seed.total_dv_mps < best.total_dv_mps:
            best = seed
            departure_s = float(candidate)

    coast = kepler_dense_guess(
        r0_m=initial.r_m,
        v0_mps=initial.v_mps,
        t0_s=0.0,
        tf_s=departure_s,
        npts=coast_segments + 1,
        mu_m3ps2=mu_m3ps2,
    )
    if best is None:
        # The general seed builder can still use a ballistic midpoint guess.
        velocity = coast[-1][3:6]
        earliest_end = max(earliest_finish, departure_s + required_transfer_s)
        latest_end = min(latest_finish, departure_s + max_transfer_s)
        end_time = 0.5 * (earliest_end + latest_end)
    else:
        velocity = best.v1_mps
        end_time = departure_s + best.tof_s
    transfer = kepler_dense_guess(
        r0_m=coast[-1][:3],
        v0_mps=velocity,
        t0_s=departure_s,
        tf_s=end_time,
        npts=transfer_segments + 1,
        mu_m3ps2=mu_m3ps2,
    )
    return PrecoastGuess(coast, transfer, departure_s, best)
