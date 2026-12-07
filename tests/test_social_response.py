"""Verify that observable local cues can transmit an escape response."""

import json
from dataclasses import replace

import numpy as np
import pytest

from shoalsim.model.configuration import DEFAULTS, Configuration
from shoalsim.model.simulation import Simulation
from shoalsim.model.social_response import SocialReaction, social_targets

ENCOUNTER = replace(
    DEFAULTS,
    population=2,
    width=20,
    height=20,
    noise=0,
    time_step=0.25,
    repulsion_radius=0,
    orientation_radius=0,
    attraction_radius=5,
    turn_rate=720,
    field_of_view=360,
    predator_enabled=True,
    predator_chase_speed=0,
    predator_detection_radius=2,
    escape_speed_multiplier=2,
    social_escape_enabled=True,
)


def test_social_cue_uses_both_thresholds_and_local_visibility() -> None:
    """Reject distant, hidden, slow and straight-swimming neighbours."""
    distances = np.full((8, 8), np.inf)
    distances[0] = [np.inf, 6, 1, 2, 2, 3, 1.5, 3]
    visible = np.ones_like(distances, dtype=bool)
    visible[0, 2] = False
    speeds = np.array([4, 3, 3, 3, 2, 3, 2.1, 3], dtype=float)
    turns = np.array([40, 40, 40, 10, 40, 30, 40, 40], dtype=float)
    result = social_targets(ENCOUNTER, distances, visible, speeds, turns)
    np.testing.assert_array_equal(result, [5, -1, -1, -1, -1, -1, -1, -1])


@pytest.mark.parametrize(("recovery", "speed_after_cue"), [(0.0, 2.0), (1.0, 2.75)])
def test_fish_copies_a_neighbour_outside_direct_detection(
    recovery: float, speed_after_cue: float
) -> None:
    """Copy a neighbour and apply the configured recovery once its cue ends.

    :param recovery: Configured recovery duration in seconds.
    :param speed_after_cue: Expected swimming speed after one step without a cue.
    """
    positions = np.array([[11.0, 10.0], [13.0, 10.0]])
    headings = np.array([np.pi / 2, np.pi])
    enabled = Simulation(
        replace(ENCOUNTER, escape_recovery_timescale=recovery),
        positions=positions,
        headings=headings,
    )
    control = Simulation(
        replace(ENCOUNTER, social_escape_enabled=False),
        positions=positions,
        headings=headings,
    )
    first = enabled.advance()
    np.testing.assert_array_equal(first.speeds, [3, 2])
    np.testing.assert_array_equal(first.positions, control.advance().positions)

    second = enabled.advance()
    baseline = control.advance()
    assert second.speeds is not None and baseline.speeds is not None
    assert second.speeds[1] == 3
    assert baseline.speeds[1] == 2
    assert second.headings[1] == pytest.approx(0)
    assert abs(baseline.headings[1]) == pytest.approx(np.pi)

    third = enabled.advance()
    assert third.speeds is not None
    assert third.speeds[1] == pytest.approx(speed_after_cue)


@pytest.mark.parametrize(
    "settings",
    [
        {"social_escape_enabled": 1},
        {"social_speed_threshold": 0.9},
        {"social_turn_threshold": 0},
        {"social_reaction_latency": -0.1},
        {"social_reaction_latency": float("inf")},
        {"social_response_strength": float("nan")},
    ],
)
def test_invalid_social_configuration(settings: dict[str, int | float]) -> None:
    """Validate the social toggle, thresholds and steering weight.

    :param settings: Invalid social response settings.
    """
    with pytest.raises(ValueError):
        replace(DEFAULTS, **settings)


def test_existing_stage_two_configuration_defaults_to_no_social_response() -> None:
    """Read older settings without activating copying or changing escape speed."""
    assert Configuration.from_json(ENCOUNTER.to_json()) == ENCOUNTER
    data = json.loads(ENCOUNTER.to_json())
    data["parameters"] = {
        name: value
        for name, value in data["parameters"].items()
        if not name.startswith("social_") and name != "escape_recovery_timescale"
    }
    restored = Configuration.from_json(json.dumps(data))
    assert restored == replace(ENCOUNTER, social_escape_enabled=False)


def test_latency_restarts_when_selected_neighbour_changes() -> None:
    """Require a continuous cue and round non-integral delays up."""
    config = replace(ENCOUNTER, time_step=0.1, social_reaction_latency=0.21)
    reaction = SocialReaction(config)
    selections = [1, 1, -1, 1, 1, 0, 0, 0, 0, -1, 0]
    expected = [
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        True,
        False,
        False,
    ]
    actual = [
        reaction.ready(np.array([target, -1], dtype=np.intp), step)[0]
        for step, target in enumerate(selections)
    ]
    assert actual == expected


def test_latency_delays_steering_and_acceleration_by_one_step() -> None:
    """Apply both parts of copying after the delay and direct escape immediately."""
    config = replace(ENCOUNTER, turn_rate=90)
    positions = np.array([[11.0, 10.0], [14.0, 10.0]])
    headings = np.array([np.pi / 2, np.pi])
    immediate = Simulation(config, positions=positions, headings=headings)
    delayed = Simulation(
        replace(config, social_reaction_latency=0.25),
        positions=positions,
        headings=headings,
    )
    np.testing.assert_array_equal(immediate.advance().speeds, [3, 2])
    np.testing.assert_array_equal(delayed.advance().speeds, [3, 2])
    second_immediate = immediate.advance()
    second_delayed = delayed.advance()
    np.testing.assert_array_equal(second_immediate.speeds, [4, 3])
    np.testing.assert_array_equal(second_delayed.speeds, [4, 2])
    assert second_delayed.headings[1] != pytest.approx(second_immediate.headings[1])
    third_delayed = delayed.advance()
    assert third_delayed.speeds is not None
    assert third_delayed.speeds[1] == 3


def test_existing_stage_three_configuration_defaults_to_zero_latency() -> None:
    """Keep immediate copying for configurations saved before Stage 4."""
    data = json.loads(ENCOUNTER.to_json())
    del data["parameters"]["social_reaction_latency"]
    del data["parameters"]["escape_recovery_timescale"]
    assert Configuration.from_json(json.dumps(data)) == ENCOUNTER
