from __future__ import annotations

import importlib.util
import runpy
from pathlib import Path

import numpy as np
import pytest

from octavian.cislunar import CR3BPSystem
from octavian.solution import Solution
from octavian.solvers.preconfigured import RendezvousResult
from octavian.types import Maneuver

ROOT = Path(__file__).resolve().parents[1]


def _fake_solution() -> Solution:
    traj = np.zeros((3, 7), dtype=float)
    # Give the synthetic orbit a finite plotting extent in both planar axes.
    traj[1, :2] = [1.0, 0.5]
    traj[:, 6] = [0.0, 100.0, 200.0]
    maneuvers = [
        Maneuver(
            r_m=[0.0, 0.0, 0.0],
            t_s=100.0,
            dv_mps=[2.0, 0.0, 0.0],
            name="Δv (transfer front/link)",
        ),
        Maneuver(
            r_m=[0.0, 0.0, 0.0],
            t_s=200.0,
            dv_mps=[-1.0, 0.0, 0.0],
            name="Δv (terminal)",
        ),
    ]
    chief_history = np.asarray(
        [
            [7_000_000.0, 0.0, 0.0, 0.0, 7_546.0, 0.0, 0.0],
            [7_000_000.0, 0.0, 0.0, 0.0, 7_546.0, 0.0, 100.0],
            [7_000_000.0, 0.0, 0.0, 0.0, 7_546.0, 0.0, 200.0],
        ]
    )
    deputy_history = chief_history.copy()
    deputy_history[:, 0] += 100.0
    res = RendezvousResult(
        converged=True,
        traj=traj,
        maneuvers=maneuvers,
        last_obj=2.0,
        info={
            "dynamics_model": "cwh",
            "state_layouts": ["coupled_relative_eci"],
            "mu_m3ps2": 3.986004418e14,
            "chemical_burns": [
                {
                    "phase": "burn",
                    "propellant_used_kg": 1.0,
                    "equivalent_dv_mps": 143.98885710585398,
                }
            ],
            "powered_phases": [
                {
                    "phase": "burn",
                    "kind": "low_thrust",
                    "propellant_used_kg": 1.0,
                    "equivalent_dv_mps": 143.98885710585398,
                }
            ],
            "phase_solver_trajectories": [
                np.column_stack(
                    [traj[:, :6], [23, 22.5, 22], traj[:, 6], np.zeros((3, 3))]
                ).tolist()
            ],
            "phase_time_columns": [7],
            "phase_mass_trajectories": [np.column_stack([traj[:, 6], [23, 22.5, 22]]).tolist()],
            "phase_thrust_trajectories": [
                np.column_stack([traj[:, 6], np.ones(3), np.full(3, 0.1)]).tolist()
            ],
            "phase_guess_info": {
                0: {
                    "seed_tof_s": 3_600.0,
                    "seed_final_radius_m": 8_000_000.0,
                }
            },
            "constraint_report": [],
            "chief_trajectory_eci": chief_history.tolist(),
            "deputy_trajectory_eci": deputy_history.tolist(),
            "phase_segments": [
                {"name": "burn", "t_start_s": 0.0, "t_end_s": 100.0, "color": "red"},
                {"name": "coast", "t_start_s": 100.0, "t_end_s": 200.0, "color": "blue"},
            ],
        },
    )
    return Solution(ok=True, result=res)


@pytest.mark.parametrize(
    ("script_rel", "expected_solve_calls"),
    [
        ("examples/composable/earth_centered/01_single_phase_terminal_dv_objective.py", 1),
        ("examples/composable/earth_centered/02_precoast_continuous_link.py", 1),
        ("examples/composable/earth_centered/03_precoast_impulsive_link.py", 1),
        ("examples/composable/earth_centered/04_terminal_velocity_hard_vs_objective.py", 2),
        ("examples/composable/earth_centered/05_plot_with_maneuvers.py", 1),
        ("examples/composable/earth_centered/06_precoast_impulsive_link_3burn.py", 1),
        ("examples/composable/earth_centered/07_terminal_orbital_elements.py", 2),
        ("examples/composable/earth_centered/08_chemical_burn_j2.py", 1),
        ("examples/composable/earth_centered/10_sun_moon_perturbations.py", 1),
        ("examples/composable/earth_centered/11_low_thrust_orbit_raise.py", 1),
        ("examples/composable/earth_centered/11c_low_thrust_perturbation_continuation.py", 4),
        ("examples/composable/earth_centered/11d_circular_equatorial_target.py", 2),
        ("examples/composable/earth_centered/11e_mean_element_propagation.py", 0),
        ("examples/composable/earth_centered/12_thrust_frames_and_attitude.py", 1),
        ("examples/composable/earth_centered/13_cannonball_drag_srp.py", 1),
        ("examples/composable/relative/16_cwh_relative_rendezvous.py", 1),
        ("examples/composable/relative/17_cwh_safety_corridor.py", 1),
        ("examples/composable/relative/19_nonlinear_relative_rendezvous.py", 1),
        ("examples/composable/relative/20_perturbed_relative_solar.py", 1),
        ("examples/composable/relative/22_damico_free_time_target.py", 1),
        ("examples/composable/relative/23_safety_ellipse_transfer.py", 1),
        ("examples/composable/relative/24_relative_finite_burn_coast.py", 1),
        ("examples/composable/relative/25_relative_three_burn_transfer.py", 1),
        ("examples/composable/relative/26_perturbed_relative_element_propagation.py", 0),
        ("examples/composable/relative/28_classical_relative_elements.py", 1),
        ("examples/composable/cislunar/29_earth_moon_cr3bp.py", 0),
        ("examples/composable/cislunar/30_canonical_periodic_orbit.py", 1),
        ("examples/composable/cislunar/31_periodic_orbit_transfer.py", 1),
        ("examples/composable/cislunar/32_high_fidelity_recapture.py", 1),
        ("examples/composable/cislunar/33_jacobi_targeted_periodic_orbit.py", 1),
    ],
)
def test_composable_examples_run_as_scenarios(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, script_rel: str, expected_solve_calls: int
) -> None:
    if script_rel.endswith("08_chemical_burn_j2.py") and not any(
        importlib.util.find_spec(name) is not None
        for name in ("octavian.octavian_harmonics_native", "octavian_harmonics_native")
    ):
        pytest.skip("The J2 reference propagation uses the native backend; covered by native CI")
    monkeypatch.chdir(tmp_path)
    missions = []
    plotted = []
    plotted_trajectories = []

    def fake_solve(self):  # type: ignore[no-untyped-def]
        missions.append(self)
        return _fake_solution()

    def fake_plot(*args, **kwargs):  # type: ignore[no-untyped-def]
        if args:
            plotted_trajectories.append(np.asarray(args[0], dtype=float))
        if "out_html" in kwargs:
            plotted.append(kwargs["out_html"])
        elif len(args) >= 2:
            plotted.append(args[1])

    monkeypatch.setattr("octavian.mission.Mission.solve", fake_solve, raising=True)
    monkeypatch.setattr("octavian.viz.plotly.save_trajectory_html", fake_plot, raising=True)
    monkeypatch.setattr("octavian.viz.save_trajectory_html", fake_plot, raising=True)
    monkeypatch.setattr(
        "octavian.viz.plotly.save_relative_trajectory_html",
        fake_plot,
        raising=True,
    )
    monkeypatch.setattr(
        "octavian.viz.save_relative_trajectory_html",
        fake_plot,
        raising=True,
    )
    monkeypatch.setattr(
        "octavian.viz.plotly.save_trajectory_diagnostics_html",
        fake_plot,
        raising=True,
    )
    monkeypatch.setattr(
        "octavian.viz.save_trajectory_diagnostics_html",
        fake_plot,
        raising=True,
    )
    monkeypatch.setattr(
        "octavian.viz.plotly.save_cr3bp_trajectory_html",
        fake_plot,
        raising=True,
    )
    monkeypatch.setattr(
        "octavian.viz.save_cr3bp_trajectory_html",
        fake_plot,
        raising=True,
    )

    runpy.run_path(str(ROOT / script_rel), run_name="__main__")

    assert len(missions) == expected_solve_calls
    assert len(plotted) >= 1

    if script_rel.endswith("01_single_phase_terminal_dv_objective.py"):
        assert len(missions[0].phases) == 1
        assert missions[0].phases[0].variables
    elif script_rel.endswith("02_precoast_continuous_link.py"):
        assert len(missions[0].phases) == 2
        assert missions[0].phases[1].link.kind == "continuous"
    elif script_rel.endswith("03_precoast_impulsive_link.py"):
        assert len(missions[0].phases) == 2
        assert missions[0].phases[1].link.kind == "impulsive"
    elif script_rel.endswith("06_precoast_impulsive_link_3burn.py"):
        assert len(missions[0].phases) == 3
        assert missions[0].phases[1].link.kind == "impulsive"
        assert missions[0].phases[2].link.kind == "impulsive"
    elif script_rel.endswith("07_terminal_orbital_elements.py"):
        assert len(missions) == 2
        assert all(len(mission.phases) == 1 for mission in missions)
        assert len(missions[0].phases[0].variables) == 1
        assert len(missions[1].phases[0].variables) == 2
    elif script_rel.endswith("08_chemical_burn_j2.py"):
        assert [phase.mode for phase in missions[0].phases] == [
            "chemical_burn",
            "coast",
            "chemical_burn",
        ]
        assert plotted == ["traj_composable_chemical_burn_j2.html"]
    elif script_rel.endswith("10_sun_moon_perturbations.py"):
        mission = missions[0]
        perturbations = mission.phases[0].dynamics.active_perturbations()
        assert mission.initial_epoch == "2026-01-01T00:00:00Z"
        assert perturbations.j2 is False
        assert perturbations.spherical_harmonics.degree == 8
        assert perturbations.spherical_harmonics.order == 8
        assert perturbations.spherical_harmonics.backend == "cpp"
        assert perturbations.active_third_bodies() == ("moon", "sun")
        assert plotted == ["traj_composable_sun_moon_perturbations.html"]
    elif script_rel.endswith("16_cwh_relative_rendezvous.py"):
        mission = missions[0]
        assert mission.phases[0].mode == "relative_coast"
        assert mission.phases[0].dynamics.frame.kind == "relative"
        assert mission.phases[0].dynamics.model.mean_motion_radps > 0.0
        assert plotted == [
            "traj_composable_cwh_relative_rendezvous.html",
            "diagnostics_composable_cwh_relative_rendezvous.html",
        ]
    elif script_rel.endswith("17_cwh_safety_corridor.py"):
        mission = missions[0]
        kinds = [constraint.kind for constraint in mission.phases[0].constraints]
        assert "keep_out_sphere" in kinds
        assert "approach_cone" in kinds
        assert "lighting_angle" in kinds
        assert plotted == [
            "traj_composable_cwh_safety_corridor.html",
            "diagnostics_composable_cwh_safety_corridor.html",
        ]
    elif script_rel.endswith("19_nonlinear_relative_rendezvous.py"):
        phase = missions[0].phases[0]
        assert phase.dynamics.model.chief_initial_state_eci is not None
        assert phase.dynamics.active_perturbations().j2 is False
        assert plotted == [
            "traj_composable_nonlinear_relative_rendezvous.html",
            "diagnostics_composable_nonlinear_relative_rendezvous.html",
        ]
    elif script_rel.endswith("11_low_thrust_orbit_raise.py"):
        mission = missions[0]
        phase = mission.phases[0]
        assert phase.mode == "low_thrust"
        assert phase.initial_guess.throttle == pytest.approx(0.85)
        assert mission.objectives[0].kind == "propellant"
        assert plotted == [
            "traj_composable_low_thrust_orbit_raise.html",
            "diagnostics_composable_low_thrust_orbit_raise.html",
        ]
    elif script_rel.endswith("11c_low_thrust_perturbation_continuation.py"):
        from octavian.guesses import LowThrustQLawGuess, TrajectoryGuess

        forces = [mission.phases[0].dynamics.active_perturbations() for mission in missions]
        assert not forces[0].j2 and forces[0].spherical_harmonics is None
        assert forces[1].j2
        assert forces[2].spherical_harmonics.degree == forces[2].spherical_harmonics.order == 8
        assert forces[2].active_third_bodies() == ()
        assert forces[3].active_third_bodies() == ("moon", "sun")
        assert isinstance(missions[0].phases[0].initial_guess, LowThrustQLawGuess)
        for mission in missions:
            assert mission.initial_epoch == "2026-01-01T00:00:00Z"
            assert mission.mesh_nsegs_transfer == 160
            assert mission.phases[0].dynamics.mu_m3ps2 == pytest.approx(3.986004415e14)
        for mission in missions[1:]:
            guess = mission.phases[0].initial_guess
            assert isinstance(guess, TrajectoryGuess) and guess.time_column == 7
            np.testing.assert_array_equal(guess.rows[:, 6], [23, 22.5, 22])
        assert plotted == [
            "traj_low_thrust_perturbation_continuation_throttle.html",
            "traj_low_thrust_perturbation_continuation_firing.html",
            "diagnostics_low_thrust_perturbation_continuation.html",
        ]
    elif script_rel.endswith("12_thrust_frames_and_attitude.py"):
        mission = missions[0]
        control = mission.phases[0].thrust_control
        assert control.representation == "euler"
        assert control.frame == "ric"
        assert control.max_slew_rate_radps == pytest.approx(np.deg2rad(0.5))
        assert plotted == ["traj_composable_thrust_frames_and_attitude.html"]
    elif script_rel.endswith("13_cannonball_drag_srp.py") and "earth_centered" in script_rel:
        mission = missions[0]
        phase = mission.phases[0]
        perturbations = phase.dynamics.active_perturbations()
        assert perturbations.j2 is True
        assert perturbations.drag is True
        assert perturbations.srp is True
        assert phase.spacecraft.cannonball is not None
        assert plotted == [
            "traj_inertial_cannonball_drag_srp.html",
            "diagnostics_inertial_cannonball_drag_srp.html",
        ]
    elif script_rel.endswith("23_safety_ellipse_transfer.py"):
        mission = missions[0]
        initial_coast, transfer = mission.phases
        assert initial_coast.tof_is_relative is True
        assert transfer.tof_is_relative is True
        assert transfer.dynamics.model.propagation_mode.value == "coupled_eci"
        perturbations = transfer.dynamics.active_perturbations()
        assert perturbations.j2 is True
        assert perturbations.sun is True
        assert mission.initial_epoch is not None
        assert [constraint.kind for constraint in transfer.constraints] == [
            "state",
            "solar_phase_angle",
        ]
        assert [variable.where for variable in transfer.variables] == [
            "Front",
            "Back",
        ]
        assert mission.objectives[0].kind == "delta_v"
        assert plotted == [
            "traj_safety_ellipse_transfer.html",
            "diagnostics_safety_ellipse_transfer.html",
        ]
        assert len(plotted_trajectories) == 2
        assert plotted_trajectories[0][0, 6] == pytest.approx(0.0)
        assert plotted_trajectories[0][-1, 6] == pytest.approx(10_200.0)
        assert plotted_trajectories[0].shape[0] > _fake_solution().traj.shape[0]
    elif script_rel.endswith("22_damico_free_time_target.py"):
        mission = missions[0]
        phase = mission.phases[0]
        assert phase.dynamics.model.propagation_mode.value == "damico"
        assert [constraint.kind for constraint in phase.constraints] == [
            "relative_orbital_elements",
            "relative_orbital_element",
        ]
        assert plotted == [
            "traj_composable_damico_free_time.html",
            "diagnostics_composable_damico_free_time.html",
        ]
        assert len(plotted_trajectories) == 2
        assert plotted_trajectories[0][0, 6] == pytest.approx(0.0)
        assert plotted_trajectories[0][-1, 6] == pytest.approx(1_400.0)
        assert plotted_trajectories[0].shape[0] > _fake_solution().traj.shape[0]
    elif script_rel.endswith("24_relative_finite_burn_coast.py"):
        mission = missions[0]
        assert [phase.mode for phase in mission.phases] == [
            "finite_thrust",
            "relative_coast",
            "finite_thrust",
        ]
        assert all(
            phase.dynamics.model.propagation_mode.value == "coupled_eci" for phase in mission.phases
        )
        assert mission.phases[1].previous is mission.phases[0]
        assert mission.phases[2].previous is mission.phases[1]
        assert mission.objectives[0].kind == "propellant"
        assert plotted == [
            "traj_composable_relative_finite_burn_coast.html",
            "diagnostics_composable_relative_finite_burn_coast.html",
        ]
    elif script_rel.endswith("25_relative_three_burn_transfer.py"):
        mission = missions[0]
        assert [phase.name for phase in mission.phases] == [
            "initial_coast",
            "transfer_1",
            "transfer_2",
        ]
        assert all(phase.tof_is_relative for phase in mission.phases)
        assert [len(phase.variables) for phase in mission.phases] == [0, 1, 2]
        assert plotted == [
            "traj_composable_relative_three_burn.html",
            "diagnostics_composable_relative_three_burn.html",
        ]
    elif script_rel.endswith("26_perturbed_relative_element_propagation.py"):
        assert missions == []
        assert plotted == [
            "traj_perturbed_relative_elements.html",
            "diagnostics_perturbed_relative_elements.html",
        ]
    elif script_rel.endswith("29_earth_moon_cr3bp.py"):
        assert missions == []
        assert plotted == ["traj_composable_earth_moon_cr3bp.html"]
    elif script_rel.endswith("28_classical_relative_elements.py"):
        phase = missions[0].phases[0]
        assert phase.dynamics.model.propagation_mode.value == "classical_elements"
        assert [constraint.kind for constraint in phase.constraints] == [
            "relative_orbital_elements",
            "relative_orbital_element",
        ]
        assert plotted == [
            "traj_classical_relative_elements.html",
            "diagnostics_classical_relative_elements.html",
        ]
    elif script_rel.endswith("30_canonical_periodic_orbit.py"):
        phase = missions[0].phases[0]
        assert phase.dynamics.model == CR3BPSystem.earth_moon()
        assert phase.dynamics.cr3bp_dimensional is False
        assert [constraint.kind for constraint in phase.constraints] == [
            "periodic_state",
            "state_component",
            "state_component",
        ]
        assert plotted == [
            "traj_canonical_L1_periodic_orbit.html",
            "diagnostics_canonical_L1_periodic_orbit.html",
        ]
    elif script_rel.endswith("31_periodic_orbit_transfer.py"):
        mission = missions[0]
        assert [phase.name for phase in mission.phases] == [
            "coast_on_L1_orbit",
            "L1_to_L2_transfer",
            "coast_on_L2_orbit",
        ]
        assert [phase.link.kind if phase.link else None for phase in mission.phases] == [
            None,
            "impulsive",
            "impulsive",
        ]
        assert plotted == [
            "traj_L1_to_L2_periodic_orbits.html",
            "diagnostics_L1_to_L2_periodic_orbits.html",
        ]
    elif script_rel.endswith("32_high_fidelity_recapture.py"):
        mission = missions[0]
        perturbations = mission.phases[0].dynamics.active_perturbations()
        assert perturbations.j2 is True
        assert perturbations.active_third_bodies() == ("moon", "sun")
        assert perturbations.srp is True
        assert plotted == [
            "traj_high_fidelity_cislunar_recapture.html",
            "diagnostics_high_fidelity_cislunar_recapture.html",
        ]
    elif script_rel.endswith("33_jacobi_targeted_periodic_orbit.py"):
        phase = missions[0].phases[0]
        assert phase.dynamics.cr3bp_dimensional is False
        assert [constraint.kind for constraint in phase.constraints] == [
            "periodic_state",
            "state_component",
            "jacobi_constant",
        ]
        jacobi_target = phase.constraints[-1]
        assert jacobi_target.target == pytest.approx(3.16)
        assert jacobi_target.dimensional is False
        assert plotted == [
            "traj_jacobi_targeted_L1_periodic_orbit.html",
            "diagnostics_jacobi_targeted_L1_periodic_orbit.html",
        ]
    elif script_rel.endswith("20_perturbed_relative_solar.py"):
        mission = missions[0]
        phase = mission.phases[0]
        perturbations = phase.dynamics.active_perturbations()
        assert mission.initial_epoch == "2026-01-01T00:00:00Z"
        assert perturbations.j2 is True
        assert perturbations.sun is True
        assert phase.dynamics.model.chief_initial_state_eci is not None
        assert "solar_phase_angle" in [constraint.kind for constraint in phase.constraints]
        assert plotted == [
            "traj_composable_perturbed_relative_solar.html",
            "diagnostics_composable_perturbed_relative_solar.html",
        ]
    elif script_rel.endswith("07_terminal_orbital_elements.py"):
        assert len(missions[0].phases) == 1
        kinds = [getattr(c, "kind", "") for c in missions[0].phases[0].constraints]
        assert "semi_major_axis" in kinds
        assert "eccentricity" in kinds
        assert "inclination_deg" in kinds
        assert len(missions[0].phases[0].variables) == 2


def test_relative_representation_example_round_trips(capsys) -> None:
    runpy.run_path(
        str(ROOT / "examples/composable/relative/18_relative_representations.py"),
        run_name="__main__",
    )
    output = capsys.readouterr().out
    assert "Recovered deputy RIC state" in output
    assert "relative orbital elements" in output
