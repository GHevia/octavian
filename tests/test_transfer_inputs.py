"""Verify that builders and legacy inputs reach the same mission compiler."""

import numpy as np
import pytest

from octavian import (
    Dynamics,
    Perturbations,
    SolveConfig,
    SolverOptions,
    constraints,
    guesses,
    objectives,
    state,
    two_burn_rendezvous,
)
from octavian.compiler import resolve_mission
from octavian.specs import TwoImpulseFreeTimeSpec, TwoImpulsePreCoastSpec


def _mission(*, precoast=False):
    return two_burn_rendezvous(
        state([7e6, 0, 0], [0, 7500, 0]),
        state([0, 7e6, 0], [-7500, 0, 0]),
        precoast=precoast,
        nsegs=30,
        solver_options=SolverOptions(asset_threads=(1, 1)),
    )


@pytest.mark.parametrize(
    "dynamics",
    [
        Dynamics(sun=True),
        Dynamics(moon=True),
        Dynamics(drag=True),
        Dynamics(srp=True),
        Dynamics(perturbations=Perturbations(third_bodies=("luna",))),
    ],
)
def test_perturbations_cannot_disappear_in_a_two_body_spec(dynamics):
    mission = _mission()
    mission.initial_epoch = "2026-01-01T00:00:00Z"
    mission.phases[0].dynamics = dynamics
    assert resolve_mission(mission).phases[0].dynamics.perturbed


def test_explicit_empty_perturbations_override_flags():
    mission = _mission()
    mission.phases[0].dynamics = Dynamics(moon=True, perturbations=Perturbations())
    assert not resolve_mission(mission).phases[0].dynamics.perturbed


def test_explicit_guess_requires_compilation():
    mission = _mission()
    mission.phases[0].initial_guess = guesses.trajectory(
        [[7e6, 0, 0, 0, 7500, 0, 0], [0, 7e6, 0, -7500, 0, 0, 1400]]
    )
    assert resolve_mission(mission).phases[0].phase.initial_guess is mission.phases[0].initial_guess


def test_explicit_zero_weights_override_defaults():
    mission = _mission()
    mission.w_time = 3.0
    mission.objectives = [objectives.minimize_total_delta_v(0), objectives.minimize_total_time(0)]
    costs = resolve_mission(mission).objectives
    assert [cost.weight for cost in costs] == [0.0, 0.0]


@pytest.mark.parametrize("precoast", [False, True])
def test_path_constraint_keeps_rendezvous_endpoints_and_impulses(precoast):
    pytest.importorskip("asset_asrl", exc_type=ImportError)
    mission = _mission(precoast=precoast)
    path_constraint = constraints.min_radius(6.5e6)
    mission.phases[-1].constraints.append(path_constraint)
    mission.validate()
    before = [list(phase.constraints) for phase in mission.phases]
    compiled = resolve_mission(mission).mission
    if precoast:
        assert compiled.phases[1].previous is compiled.phases[0]
    solution = mission.solve()
    assert solution.ok
    assert solution.result.info["backend"] == "asset_composable"
    assert len(solution.result.maneuvers) == 2
    np.testing.assert_allclose(solution.result.traj[0, :3], [7e6, 0, 0], atol=1)
    np.testing.assert_allclose(solution.result.traj[-1, :3], [0, 7e6, 0], atol=1)
    assert [phase.constraints for phase in mission.phases] == before
    assert mission.phases[-1].constraints.count(path_constraint) == 1
    assert len(mission.phases[-1].variables) == 2


def test_infeasible_minimum_radius_cannot_report_success():
    pytest.importorskip("asset_asrl", exc_type=ImportError)
    mission = _mission()
    mission.phases[0].constraints.append(constraints.min_radius(8e6))
    mission.solver_options.enable_adaptive_mesh = False
    mission.solver_options.max_iterations = 30
    solution = mission.solve(solve_config=SolveConfig(max_attempts=1, raise_on_fail=False))
    assert not solution.ok
    assert solution.result is not None


@pytest.mark.parametrize("precoast", [False, True])
def test_transfer_spec_preserves_departure_group_and_costs(precoast):
    from octavian.solvers.preconfigured import _transfer_mission

    original = _mission(precoast=precoast)
    original.objectives = [
        objectives.minimize_total_delta_v(2),
        objectives.minimize_total_time(0.3),
    ]
    spec_type = TwoImpulsePreCoastSpec if precoast else TwoImpulseFreeTimeSpec
    spec = spec_type(
        original.phases[0].initial_state, original.phases[-1].final_state, dv_weight=2, w_time=0.3
    )
    adapted = _transfer_mission(spec)
    start = adapted.phases[0].constraints[0]
    assert start.where == "Front"
    assert start.groups == ("R", "V", "t")
    assert adapted.objectives == original.objectives
    assert adapted.phases[-1].has_impulse("Back")


def test_precoast_duration_and_distinct_dynamics_survive_seed_selection():
    mission = _mission(precoast=True).with_defaults()
    transfer = mission.phases[1]
    transfer.tof_is_relative = True
    assert resolve_mission(mission).mission.phases[1].tof_is_relative

    transfer.tof_is_relative = False
    transfer.dynamics = Dynamics(mu_m3ps2=3.9e14)
    expanded = resolve_mission(mission).mission
    assert expanded.phases[0].dynamics is mission.phases[0].dynamics
    assert expanded.phases[1].dynamics is transfer.dynamics
