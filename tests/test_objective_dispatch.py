"""Objective extension and validation through the public solve path."""

import pytest

from octavian import Objective, SolverOptions, objectives, state, two_burn_rendezvous


def transfer():
    return two_burn_rendezvous(
        state([7e6, 0, 0], [0, 7500, 0]),
        state([0, 7e6, 0], [-7500, 0, 0]),
        solver_options=SolverOptions(asset_threads=(1, 1)),
    )


def test_unknown_objective_fails_before_any_attempt():
    mission = transfer()
    mission.objectives = [Objective(kind="minimize_peak_thrust")]
    with pytest.raises(ValueError, match="Unsupported objective.*minimize_peak_thrust"):
        mission.validate()
    with pytest.raises(ValueError, match="Unsupported objective.*minimize_peak_thrust"):
        mission.solve()


def test_legacy_kind_and_explicit_zero_keep_their_meaning():
    costs = objectives.resolve_objectives([Objective("time", 0)], 5)
    assert costs == (objectives.minimize_total_time(0),)


def test_custom_objective_gets_the_compiled_phases_without_registration():
    pytest.importorskip("asset_asrl", exc_type=ImportError)
    calls = []

    class ArrivalCost(Objective):
        def apply(self, problem, context):
            final = context.phases[-1]
            calls.append(final.layout.time_column)
            final.asset_phase.addValueObjective("Back", final.layout.time_column, self.weight)

    mission = transfer()
    mission.objectives = [ArrivalCost("arrival", 1e-3)]
    solution = mission.solve()
    assert solution.ok
    assert calls == [6]
    assert solution.result.tf_s() == pytest.approx(mission.phases[0].tof_bounds_s[0], abs=1)


def test_duplicate_weights_cannot_silently_discard_a_requested_cost():
    mission = transfer()
    mission.objectives = [Objective("time", 0), objectives.minimize_total_time(2)]
    with pytest.raises(ValueError, match="Duplicate objective 'time'"):
        mission.solve()
