"""Quick builders must preserve their physical endpoints with extra constraints."""

import numpy as np
import pytest

from octavian import SolverOptions, constraints, state, two_burn_rendezvous
from octavian.compiler import constraints as constraint_compiler


@pytest.mark.parametrize("precoast", [False, True])
@pytest.mark.parametrize("repeat", ["state", "position"])
def test_additional_arrival_target_keeps_both_burns_and_departure(precoast, repeat):
    pytest.importorskip("asset_asrl", exc_type=ImportError)
    start = state([7e6, 0, 0], [0, 7500, 0])
    end = state([0, 7e6, 0], [-7500, 0, 0])
    if repeat == "position":
        arrival = constraints.position(end.r_m, where="Back")
    else:
        arrival = constraints.state(end, where="Back")
    mission = two_burn_rendezvous(
        start,
        end,
        constraints=[arrival],
        precoast=precoast,
        solver_options=SolverOptions(asset_threads=(1, 1)),
    )
    solution = mission.solve()
    assert solution.ok
    result = solution.result
    np.testing.assert_allclose(result.traj[0, :3], start.r_m, atol=1, rtol=0)
    np.testing.assert_allclose(result.traj[-1, :3], end.r_m, atol=1, rtol=0)
    assert len(result.maneuvers) == 2


@pytest.mark.parametrize("precoast", [False, True])
def test_quick_mission_exposes_all_endpoints_before_solving(precoast):
    start = state([7e6, 0, 0], [0, 7500, 0])
    end = state([0, 7e6, 0], [-7500, 0, 0])
    mission = two_burn_rendezvous(start, end, precoast=precoast)
    first, last = mission.phases[0], mission.phases[-1]
    assert first.constraints[0].x is start
    assert first.constraints[0].groups == ("R", "V", "t")
    assert last.constraints[-1].x is end
    assert last.has_impulse("Front") and last.has_impulse("Back")
    if precoast:
        assert not first.has_impulse("Front")
        assert last.previous is first and last.link.is_impulsive()


def test_conflicting_target_is_rejected_before_optimization():
    start = state([7e6, 0, 0], [0, 7500, 0])
    end = state([0, 7e6, 0], [-7500, 0, 0])
    conflict = constraints.position(start.r_m, where="Back")
    with pytest.raises(ValueError, match="Conflicting R targets at Back"):
        two_burn_rendezvous(start, end, constraints=[conflict])
    mission = two_burn_rendezvous(start, end)
    mission.phases[0].constraints.append(conflict)
    with pytest.raises(ValueError, match="Conflicting R targets at Back"):
        mission.solve()


def test_impulse_resolution_distinguishes_endpoint_and_link_velocity():
    from octavian.compiler import resolve_mission

    start = state([7e6, 0, 0], [0, 7500, 0])
    end = state([0, 7e6, 0], [-7500, 0, 0])
    coast, transfer = resolve_mission(two_burn_rendezvous(start, end, precoast=True)).phases
    assert not coast.boundaries.front.has_impulse
    assert transfer.boundaries.front.is_link_impulse
    assert transfer.boundaries.fixed_groups("Front", ("R", "V")) == ("R", "V")
    assert transfer.boundaries.fixed_groups("Back", ("R", "V")) == ("R",)
    np.testing.assert_array_equal(transfer.boundaries.back.reference_velocity_mps, end.v_mps)


def test_explicit_arrival_velocity_conflict_cannot_change_the_objective():
    start = state([7e6, 0, 0], [0, 7500, 0])
    end = state([0, 7e6, 0], [-7500, 0, 0])
    other = state(end.r_m, [-6000, 0, 0])
    mission = two_burn_rendezvous(start, end)
    mission.phases[-1].constraints.append(constraints.state(other, where="Back"))
    with pytest.raises(ValueError, match="Conflicting V targets"):
        mission.solve()


def test_boundary_lookup_uses_the_same_location_aliases_as_factories():
    from octavian import Phase

    boundary = state([7e6, 0, 0], [0, 7500, 0])
    arrival = constraints.state(boundary, where="Back")
    departure = constraints.position(boundary.r_m, where="Front")
    orbit = constraints.eccentricity(0.0, where="Back")
    phase = Phase(constraints=[arrival, departure, orbit])
    assert constraint_compiler.get_state_constraint(phase, "final") is arrival
    assert constraint_compiler.get_position_constraint(phase, "initial") is departure
    assert constraint_compiler.orbital_element_constraints(phase, "end") == (orbit,)
