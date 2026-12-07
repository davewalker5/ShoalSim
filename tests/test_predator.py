"""Verify predator motion and local steering through the model."""

import json
from dataclasses import replace

import numpy as np
import pytest

from shoalsim.model.configuration import DEFAULTS, Boundary, Configuration
from shoalsim.model.predator import avoidance_steering
from shoalsim.model.simulation import Simulation

ENCOUNTER = replace(
    DEFAULTS,
    population=1,
    width=20,
    height=20,
    predator_enabled=True,
    predator_chase_speed=0,
    escape_speed_multiplier=1,
    predator_detection_radius=5,
    noise=0,
)


@pytest.mark.parametrize("exponent", [1, 2])
def test_response_curve(exponent: int) -> None:
    """Check both response curves from coincidence to beyond the radius.

    :param exponent: Shape of the distance-response curve.
    """
    config = replace(ENCOUNTER, predator_avoidance_exponent=exponent)
    positions = np.array([[10, 10], [11, 10], [13, 10], [15, 10], [16, 10]])
    headings = np.tile([0.0, 1.0], (len(positions), 1))
    expected = config.predator_avoidance_weight * np.array(
        [[0, 1], [0.8**exponent, 0], [0.4**exponent, 0], [0, 0], [0, 0]]
    )
    np.testing.assert_allclose(
        avoidance_steering(config, positions, headings, (10, 10)), expected
    )


@pytest.mark.parametrize(
    ("fish_x", "expected_turn"),
    [(9.0, np.deg2rad(4.5)), (5.0, 0.0), (4.0, 0.0)],
)
def test_single_fish_turn_and_speed(fish_x: float, expected_turn: float) -> None:
    """Verify local detection and that steering uses the existing movement limits.

    :param fish_x: Fish position west of the predator, in BL.
    :param expected_turn: Expected positive turn in radians.
    """
    positions = np.array([[fish_x, 10.0]])
    simulation = Simulation(ENCOUNTER, positions=positions, headings=np.array([1.0]))
    sample = simulation.advance()
    np.testing.assert_allclose(sample.headings, [1.0 + expected_turn])
    np.testing.assert_allclose(
        np.linalg.norm(sample.positions - positions),
        ENCOUNTER.speed * ENCOUNTER.time_step,
    )


def test_avoidance_competes_with_repulsion() -> None:
    """Add the weighted escape vector to repulsion before choosing a heading."""
    config = replace(ENCOUNTER, population=2, turn_rate=3600)
    positions = np.array([[11.0, 10.0], [11.0, 10.5]])
    simulation = Simulation(config, positions=positions, headings=np.zeros(2))
    expected = np.arctan2(-1, 3 * (1 - 1 / 5))
    assert simulation.advance().headings[0] == pytest.approx(expected)


@pytest.mark.parametrize(
    ("boundary", "expected_x"), [(Boundary.PERIODIC, 2.0), (Boundary.ENCLOSED, 18.0)]
)
def test_pursuit_boundary(boundary: Boundary, expected_x: float) -> None:
    """Wrap or reflect a pursuing predator as it swims across the edge.

    :param boundary: Configured domain boundary rule.
    :param expected_x: Predator X after crossing the right edge, in BL.
    """
    config = replace(
        ENCOUNTER,
        boundary=boundary,
        predator_x_percent=90,
        predator_chase_speed=4,
        predator_chase_turn_rate=0,
    )
    simulation = Simulation(config)
    for _ in range(20):
        simulation.advance()

    predator = simulation.snapshot.predator
    assert predator is not None
    assert predator.position == pytest.approx((expected_x, 10))


def test_periodic_detection() -> None:
    """Detect the predator across the seam only in a periodic domain."""
    config = replace(ENCOUNTER, predator_x_percent=5)
    positions = np.array([[19.0, 10.0]])
    directions = np.array([[0.0, 1.0]])
    np.testing.assert_allclose(
        avoidance_steering(config, positions, directions, (1, 10)), [[-1.8, 0]]
    )
    np.testing.assert_array_equal(
        avoidance_steering(
            replace(config, boundary=Boundary.ENCLOSED), positions, directions, (1, 10)
        ),
        [[0, 0]],
    )


def test_seeded_runs_and_zero_weight() -> None:
    """Preserve the baseline at zero weight and reproduce an active moving run."""
    config = replace(DEFAULTS, predator_enabled=True, predator_chase_speed=7)
    baseline = Simulation(DEFAULTS)
    neutral = Simulation(
        replace(config, predator_avoidance_weight=0, escape_speed_multiplier=1)
    )
    active = Simulation(config)
    repeated = Simulation(config)
    for _ in range(15):
        for first, second in ((baseline, neutral), (active, repeated)):
            first_sample, second_sample = first.advance(), second.advance()
            np.testing.assert_array_equal(
                first_sample.positions, second_sample.positions
            )
            np.testing.assert_array_equal(first_sample.headings, second_sample.headings)


def test_predator_settings_and_legacy_configuration() -> None:
    """Round-trip predator settings and preserve defaults for old files."""
    config = replace(ENCOUNTER, predator_chase_speed=4, predator_avoidance_exponent=2)
    assert Configuration.from_json(config.to_json()) == config
    legacy = json.loads(DEFAULTS.to_json())
    legacy["parameters"] = {
        name: value
        for name, value in legacy["parameters"].items()
        if not name.startswith(("predator_", "escape_", "social_"))
    }
    assert Configuration.from_json(json.dumps(legacy)) == DEFAULTS


@pytest.mark.parametrize(
    "settings",
    [
        {"predator_enabled": 1},
        {"predator_detection_radius": 0},
        {"predator_avoidance_weight": -1},
        {"predator_avoidance_exponent": 0},
        {"predator_x_percent": 101},
        {"predator_chase_speed": float("inf")},
    ],
)
def test_invalid_predator_settings(settings: dict[str, int | float]) -> None:
    """Reject invalid settings before computing a trajectory or response.

    :param settings: Invalid configuration overrides.
    """
    with pytest.raises(ValueError):
        replace(DEFAULTS, **settings)
