from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("asset_asrl", exc_type=ImportError)

from octavian import state, two_burn_rendezvous
from octavian.compiler.guesses import precoast
from octavian.solvers import SolverOptions, preconfigured
from octavian.specs import TwoImpulsePreCoastSpec

MU = 3.986004418e14
OPTIONS = SolverOptions(print_level=0, max_ls_iters=5, asset_threads=(1, 1))


def _boundary_states(radius_m: float):
    return (
        state([7_000e3, 0.0, 0.0], [0.0, np.sqrt(MU / 7_000e3), 0.0]),
        state([-radius_m, 0.0, 0.0], [0.0, -np.sqrt(MU / radius_m), 0.0]),
    )


@pytest.mark.parametrize("radius_m", np.linspace(8_000e3, 14_000e3, 7))
def test_quick_batch_with_zero_precoast_lower_bound(radius_m: float) -> None:
    initial, target = _boundary_states(radius_m)
    solution = two_burn_rendezvous(
        initial,
        target,
        precoast=True,
        t1_bounds_s=(0.0, 6_000.0),
        tf_bounds_s=(600.0, 20_000.0),
        nsegs=50,
        lambert_grid_size=45,
        nrevs_to_try=(0,),
        solver_options=OPTIONS,
    ).solve()

    assert solution.ok
    result = solution.result
    assert result is not None
    assert 0.0 < result.info["seed_precoast_s"] <= 6_000.0
    assert 600.0 <= result.info["seed_precoast_s"] + result.info["seed_dt_s"] <= 20_000.0
    assert 0.0 < result.info["t1_sol_s"] < result.tf_s() <= 20_000.0
    assert np.allclose(result.traj[-1, :3], target.r_m, atol=1.0)
    assert len(result.maneuvers) == 2

    # These coplanar circular transfers have a known minimum delta-v even
    # when the free departure time adds a coast around the initial orbit.
    transfer_a = 0.5 * (7_000e3 + radius_m)
    expected_dv = (
        np.sqrt(MU * (2.0 / 7_000e3 - 1.0 / transfer_a))
        - np.sqrt(MU / 7_000e3)
        + np.sqrt(MU / radius_m)
        - np.sqrt(MU * (2.0 / radius_m - 1.0 / transfer_a))
    )
    assert result.total_dv_mps() == pytest.approx(expected_dv, abs=1.0)


def test_precoast_seeds_never_extend_final_time_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    initial, target = _boundary_states(9_000e3)
    spec = TwoImpulsePreCoastSpec(
        x0=initial,
        xf=target,
        t1_bounds_s=(1.0, 20_000.0),
        tf_bounds_s=(600.0, 7_000.0),
        limit_precoast_to_one_period=False,
        min_dt_transfer_s=10.0,
        dv_front=False,
        nrevs_to_try=(0,),
    )
    propagate = precoast.propagate_cartesian_rv
    select_seed = precoast.select_lambert_seed_at_times
    departures = []
    windows = []

    def record_departure(rv, dt, mu):
        departures.append(dt)
        return propagate(rv, dt, mu)

    def check_window(**kwargs):
        departure = departures[-1]
        assert departure >= spec.min_dt_precoast_s
        times = kwargs["times_s"]
        assert np.all(times >= spec.min_dt_transfer_s)
        assert np.all(departure + times >= spec.tf_bounds_s[0])
        assert np.all(departure + times <= spec.tf_bounds_s[1])
        windows.append(times)
        return select_seed(**kwargs)

    monkeypatch.setattr(precoast, "propagate_cartesian_rv", record_departure)
    monkeypatch.setattr(precoast, "select_lambert_seed_at_times", check_window)
    result = preconfigured.solve_two_impulse_precoast(spec, options=OPTIONS)

    assert windows
    assert result.converged
    assert result.tf_s() <= spec.tf_bounds_s[1] + 1e-3


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"min_dt_precoast_s": 0.0}, "finite and positive"),
        ({"min_dt_transfer_s": float("nan")}, "finite and positive"),
        ({"min_dt_precoast_s": 2000.0}, "no room"),
        ({"min_dt_transfer_s": 8000.0}, "no room"),
    ],
)
def test_precoast_rejects_impossible_minimum_durations(overrides, message) -> None:
    initial, target = _boundary_states(9_000e3)
    spec = replace(TwoImpulsePreCoastSpec(x0=initial, xf=target), **overrides)
    with pytest.raises(ValueError, match=message):
        preconfigured.solve_two_impulse_precoast(spec, options=OPTIONS)


def test_duration_limits_keep_feasible_lambert_samples():
    unconstrained = precoast._transfer_times(100.0, 900.0, 9, None)
    bounded = precoast._transfer_times(100.0, 900.0, 9, (230.0, 770.0))
    np.testing.assert_array_equal(bounded, unconstrained[2:7])


def test_narrow_duration_window_between_grid_points_is_resampled():
    times = precoast._transfer_times(100.0, 900.0, 9, (310.0, 320.0))
    np.testing.assert_array_equal(times, np.linspace(310.0, 320.0, 9))


def test_one_feasible_flight_time_is_evaluated_once():
    times = precoast._transfer_times(100.0, 900.0, 9, (900.0, 910.0))
    np.testing.assert_array_equal(times, [900.0])


def test_composable_precoast_respects_both_duration_and_final_bounds():
    from octavian.compiler.guesses.inertial import precoast_transfer_guess

    initial, target = _boundary_states(9_000e3)
    mission = two_burn_rendezvous(initial, target, precoast=True)
    coast, transfer = mission.phases
    coast.minimum_duration_s = 0.1
    transfer.tof_is_relative = True
    transfer.tof_bounds_s = (3_000.0, 3_100.0)
    guess = precoast_transfer_guess(
        coast,
        transfer,
        mu=MU,
        t1_bounds=(0.0, 20_000.0),
        tf_bounds=(3_000.0, 7_000.0),
        nsegs0=10,
        nsegs1=20,
        precoast_grid_size=6,
        limit_precoast_to_one_period=False,
        lambert_grid_size=10,
        nrevs_to_try=(0,),
    )
    coast_rows, transfer_rows = guess.coast, guess.transfer
    departure = coast_rows[-1][6]
    arrival = transfer_rows[-1][6]
    assert departure >= 0.1
    assert transfer_rows[0][6] == pytest.approx(departure)
    assert 3_000.0 <= arrival - departure <= 3_100.0
    assert arrival <= 7_000.0
