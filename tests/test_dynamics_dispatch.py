"""Exercise a developer-supplied ODE through the ordinary mission API."""

import pytest

from octavian import Dynamics, SolverOptions, state, two_burn_rendezvous
from octavian.coordinates import CARTESIAN, EARTH_INERTIAL, SolverScaling
from octavian.dynamics import DynamicsModel, TwoBodyECI


def test_metadata_alone_cannot_select_an_unrelated_ode():
    class MetadataOnly:
        frame = EARTH_INERTIAL
        scaling = SolverScaling(7e6, 7500, 1000)

    with pytest.raises(ValueError, match="Unsupported dynamics model MetadataOnly"):
        Dynamics(model=MetadataOnly())


def test_custom_cartesian_model_validates_and_builds_the_solved_ode():
    pytest.importorskip("asset_asrl", exc_type=ImportError)
    calls = []

    class CoastModel(DynamicsModel):
        def validate(self, context):
            calls.append("validate")
            assert not context.perturbed

        def state_layout(self, context):
            calls.append("layout")
            return CARTESIAN

        def build_ode(self, context):
            calls.append("build")
            return TwoBodyECI(mu_m3ps2=context.phase.dynamics.mu_m3ps2, backend="expression")

    mission = two_burn_rendezvous(
        state([7e6, 0, 0], [0, 7500, 0]),
        state([0, 7e6, 0], [-7500, 0, 0]),
        solver_options=SolverOptions(asset_threads=(1, 1)),
    )
    mission.phases[0].dynamics = Dynamics(model=CoastModel())
    solution = mission.solve()
    assert solution.ok
    assert solution.result.info["dynamics_model"] == "CoastModel"
    assert solution.result.asset_odes[0].backend == "expression"
    assert len(solution.result.maneuvers) == 2
    assert calls.count("build") == 1
    assert "validate" in calls and "layout" in calls


def test_dimension_mismatch_fails_before_asset_receives_the_guess():
    import numpy as np

    from octavian import Phase
    from octavian.compiler.phase import compile_phase
    from octavian.compiler.resolution import resolve_phase

    class WrongDimensions:
        def XVars(self):
            return 7

        def UVars(self):
            return 0

    class MismatchedModel(DynamicsModel):
        def validate(self, context):
            pass

        def state_layout(self, context):
            return CARTESIAN

        def build_ode(self, context):
            return WrongDimensions()

    phase = Phase(name="test_coast", dynamics=Dynamics(model=MismatchedModel()))
    resolved = resolve_phase(
        phase, index=0, previous_index=None, bounds_s=None, carries_mass=False, tables={}
    )
    with pytest.raises(ValueError, match="ODE dimensions.*test_coast"):
        compile_phase(resolved, [np.zeros(7), np.ones(7)], 1)


def test_extra_state_and_independent_control_survive_a_solve_and_reseed():
    """A scalar test state needs no built-in Euler-rate or thrust control."""
    pytest.importorskip("asset_asrl", exc_type=ImportError)
    import numpy as np

    from octavian import StateLayout, constraints, guesses
    from octavian._asset import oc, vf
    from octavian.compiler.linking import link_groups

    layout = StateLayout(
        "augmented",
        state_names=(*CARTESIAN.state_names, "angle"),
        state_groups=(*CARTESIAN.state_groups, ("attitude", (6,))),
        linked_states=(("attitude", "Angle"),),
        control_names=("command",),
        control_groups=(("command", (0,)),),
    )

    class AugmentedCoast(DynamicsModel):
        def validate(self, context):
            assert not context.perturbed

        def state_layout(self, context):
            return layout

        def build_ode(self, context):
            args = oc.ODEArguments(7, 1)
            position = args.XVec().head(3)
            velocity = args.XVec().segment(3, 3)
            angle = args.XVec()[6]
            command = args.UVec()[0]
            gravity = -context.phase.dynamics.mu_m3ps2 * position.normalized_power3()
            derivative = vf.stack([velocity, gravity, (command - angle) / 100.0])
            groups = {"R": position, "V": velocity, ("time", "t"): args.TVar(), "Angle": angle}
            return oc.ODEBase(derivative, 7, 1, Vgroups=groups)

    class FixedCommand(constraints.Constraint):
        kind = family = "command"
        where = "Path"
        value = 0.25

        def apply(self, phase, context):
            phase.addBoundaryValue("Front", ["Angle"], [self.value])
            phase.addEqualCon(
                "Path", vf.Arguments(1)[0] - self.value, [context.layout.time_column + 1]
            )

    mission = two_burn_rendezvous(
        state([7e6, 0, 0], [0, 7500, 0]),
        state([0, 7e6, 0], [-7500, 0, 0]),
        solver_options=SolverOptions(asset_threads=(1, 1)),
        nsegs=20,
    )
    trajectory = mission.solve().traj
    phase = mission.phases[0]
    phase.dynamics = Dynamics(model=AugmentedCoast())
    phase.constraints.append(FixedCommand())
    rows = np.column_stack(
        [trajectory[:, :6], np.zeros(len(trajectory)), trajectory[:, 6], np.zeros(len(trajectory))]
    )
    phase.initial_guess = guesses.trajectory(rows, time_column=layout.time_column)
    solution = mission.solve()
    native = solution.trajectory_guess()
    assert native.time_column == 7
    np.testing.assert_allclose(native.rows[:, [6, 8]], 0.25, atol=1e-7)
    np.testing.assert_allclose(solution.phase_control_trajectories[0][:, 1], 0.25)
    np.testing.assert_allclose(solution.traj, native.rows[:, layout.public_rvt_columns()])
    assert link_groups(layout, layout, continuous=False, relative=False) == ["R", "Angle", "t"]
