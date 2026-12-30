"""Check which missions can use a transfer spec for Lambert seeding."""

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
from octavian.solvers.rendezvous_adapter import can_use_transfer_spec, expand_rendezvous, to_spec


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
    mission.phases[0].dynamics = dynamics
    assert not can_use_transfer_spec(mission)


def test_explicit_empty_perturbations_override_flags():
    mission = _mission()
    mission.phases[0].dynamics = Dynamics(moon=True, perturbations=Perturbations())
    assert can_use_transfer_spec(mission)


def test_explicit_guess_requires_compilation():
    mission = _mission()
    mission.phases[0].initial_guess = guesses.trajectory(
        [[7e6, 0, 0, 0, 7500, 0, 0], [0, 7e6, 0, -7500, 0, 0, 1400]]
    )
    assert not can_use_transfer_spec(mission)


def test_explicit_zero_weights_override_defaults():
    mission = _mission()
    mission.w_time = 3.0
    mission.objectives = [objectives.minimize_total_delta_v(0), objectives.minimize_total_time(0)]
    spec = to_spec(mission)
    assert spec.dv_weight == spec.w_time == 0.0


@pytest.mark.parametrize("precoast", [False, True])
def test_path_constraint_keeps_rendezvous_endpoints_and_impulses(precoast):
    pytest.importorskip("asset_asrl", exc_type=ImportError)
    mission = _mission(precoast=precoast)
    path_constraint = constraints.min_radius(6.5e6)
    mission.phases[-1].constraints.append(path_constraint)
    mission.validate()
    assert not can_use_transfer_spec(mission)
    compiled = expand_rendezvous(mission)
    if precoast:
        assert compiled.phases[1].previous is compiled.phases[0]
    solution = mission.solve()
    assert solution.ok
    assert solution.result.info["backend"] == "asset_composable"
    assert len(solution.result.maneuvers) == 2
    np.testing.assert_allclose(solution.result.traj[0, :3], [7e6, 0, 0], atol=1)
    np.testing.assert_allclose(solution.result.traj[-1, :3], [0, 7e6, 0], atol=1)
    assert mission.phases[-1].constraints == [path_constraint]
    assert all(not phase.variables for phase in mission.phases)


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
    adapted = _transfer_mission(to_spec(original.with_defaults()))
    start = adapted.phases[0].constraints[0]
    assert start.where == "Front"
    assert start.groups == ("R", "V", "t")
    assert adapted.objectives == original.objectives
    assert all(not phase.constraints for phase in original.phases)


def test_precoast_duration_and_distinct_dynamics_survive_seed_selection():
    mission = _mission(precoast=True).with_defaults()
    assert can_use_transfer_spec(mission)
    transfer = mission.phases[1]
    transfer.tof_is_relative = True
    assert not can_use_transfer_spec(mission)
    assert expand_rendezvous(mission).phases[1].tof_is_relative

    transfer.tof_is_relative = False
    transfer.dynamics = Dynamics(mu_m3ps2=3.9e14)
    assert not can_use_transfer_spec(mission)
    expanded = expand_rendezvous(mission)
    assert expanded.phases[0].dynamics is mission.phases[0].dynamics
    assert expanded.phases[1].dynamics is transfer.dynamics
