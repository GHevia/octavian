"""Resolution should never write inherited settings back into a user's script."""

import pytest

from octavian import Dynamics, Mission, Phase, Spacecraft


def test_validation_and_repeated_resolution_follow_the_current_parent():
    start = Phase(spacecraft=Spacecraft(name="sat"), dynamics=Dynamics())
    coast = Phase(previous=start)
    end = Phase(previous=coast)
    mission = Mission(phases=[start, coast, end])
    mission.validate()
    first = mission.with_defaults()
    start.dynamics = Dynamics(j2=True)
    second = mission.with_defaults()

    assert not first.phases[2].dynamics.j2
    assert second.phases[2].dynamics is start.dynamics
    assert second.phases[2].previous is second.phases[1]
    assert second.phases[1].previous is second.phases[0]
    assert second.phases[1].link.is_continuous()
    assert coast.dynamics is coast.spacecraft is coast.link is None
    assert end.dynamics is None
    assert second.phases[1].info is not coast.info


def test_explicit_overrides_and_named_spacecraft_survive_resolution():
    sat = Spacecraft(name="orbiter")
    start = Phase(spacecraft="vehicle", dynamics=Dynamics(j2=True))
    end = Phase(previous=start, dynamics=Dynamics())
    resolved = Mission(phases=[start, end], spacecraft={"vehicle": sat}).with_defaults()
    assert resolved.phases[1].spacecraft is sat
    assert resolved.phases[1].dynamics is end.dynamics
    assert start.spacecraft == "vehicle"


def test_unknown_predecessor_fails_before_optimization():
    orphan = Phase(previous=Phase())
    with pytest.raises(ValueError, match="earlier phase"):
        Mission(phases=[orphan]).validate()
