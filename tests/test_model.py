"""Deterministic checks for the three-zone simulation."""

from dataclasses import replace

import numpy as np
import pytest

from shoalsim.model.configuration import DEFAULTS, Boundary, Headings
from shoalsim.model.simulation import Simulation

CONTROLLED = replace(
    DEFAULTS, noise=0, field_of_view=360, turn_rate=3600, headings=Headings.ALIGNED
)


def test_isolated_fish_moves_and_preserves_snapshot() -> None:
    """An isolated fish travels at the configured speed without steering."""
    model = Simulation(
        replace(CONTROLLED, population=1), positions=np.array([[5.0, 8.0]])
    )
    initial = model.snapshot
    result = model.advance()
    np.testing.assert_allclose(result.positions, [[5.1, 8.0]])
    np.testing.assert_allclose(result.headings, [0.0])
    np.testing.assert_allclose(initial.positions, [[5.0, 8.0]])
    assert initial.step == 0
    assert result.step == 1
    assert not result.positions.flags.writeable


@pytest.mark.parametrize(
    ("distance", "expected"),
    [(0.5, [-180, 0]), (3, [90, 0]), (8, [0, -180])],
)
def test_two_fish_zones(distance: float, expected: list[int]) -> None:
    """
    Isolate repulsion, synchronous alignment and attraction using two fish.

    :param distance: Separation in body lengths.
    :param expected: Expected headings in degrees.
    """
    model = Simulation(
        replace(CONTROLLED, population=2),
        positions=np.array([[20.0, 20.0], [20.0 + distance, 20.0]]),
        headings=np.deg2rad([0, 90]),
    )
    np.testing.assert_allclose(np.rad2deg(model.advance().headings), expected)


def test_repulsion_takes_priority_and_sees_behind() -> None:
    """A close fish behind takes precedence over a visible aligned neighbour."""
    model = Simulation(
        replace(CONTROLLED, population=3, field_of_view=90),
        positions=np.array([[20.0, 20.0], [19.5, 20.0], [23.0, 20.0]]),
        headings=np.deg2rad([0, 0, 90]),
    )
    assert model.advance().headings[0] == pytest.approx(0)


def test_field_of_view_hides_distant_neighbour() -> None:
    """A neighbour behind the fish cannot influence alignment or attraction."""
    model = Simulation(
        replace(CONTROLLED, population=2, field_of_view=90),
        positions=np.array([[20.0, 20.0], [17.0, 20.0]]),
        headings=np.deg2rad([0, 90]),
    )
    assert model.advance().headings[0] == pytest.approx(0)


def test_orientation_and_attraction_combine() -> None:
    """Normalised orientation and attraction directions have equal weight."""
    model = Simulation(
        replace(CONTROLLED, population=3),
        positions=np.array([[20.0, 20.0], [23.0, 20.0], [28.0, 20.0]]),
        headings=np.deg2rad([0, 90, 0]),
    )
    assert np.rad2deg(model.advance().headings[0]) == pytest.approx(45)


def test_turn_rate_limits_shortest_turn() -> None:
    """Cross the angle seam along the shortest route at the turn limit."""
    model = Simulation(
        replace(CONTROLLED, population=2, turn_rate=90),
        positions=np.array([[20.0, 20.0], [23.0, 20.0]]),
        headings=np.deg2rad([170, -170]),
    )
    np.testing.assert_allclose(np.rad2deg(model.advance().headings), [174.5, -174.5])


def test_periodic_neighbours_use_minimum_image() -> None:
    """Fish attract across the seam and cross it when the step permits."""
    model = Simulation(
        replace(CONTROLLED, population=2, repulsion_radius=0, orientation_radius=0),
        positions=np.array([[0.05, 5.0], [99.8, 5.0]]),
    )
    result = model.advance()
    np.testing.assert_allclose(result.positions[:, 0], [99.95, 99.9])
    np.testing.assert_allclose(result.headings, [-np.pi, 0])


@pytest.mark.parametrize(
    ("speed", "expected_x", "expected_heading"),
    [(0.25, 1, -np.pi), (0.5, 0.75, -np.pi), (2.5, 0.75, -np.pi), (3.25, 0, 0)],
)
def test_enclosed_reflection(
    speed: float, expected_x: float, expected_heading: float
) -> None:
    """
    Check specular reflection at exact hits and across multiple crossings.

    :param speed: Speed in BL/s.
    :param expected_x: Folded x-coordinate after one second.
    :param expected_heading: Reflected heading in radians.
    """
    model = Simulation(
        replace(
            CONTROLLED,
            population=1,
            boundary=Boundary.ENCLOSED,
            width=1,
            height=1,
            time_step=1,
            speed=speed,
        ),
        positions=np.array([[0.75, 0.5]]),
    )
    result = model.advance()
    np.testing.assert_allclose(result.positions, [[expected_x, 0.5]])
    np.testing.assert_allclose(result.headings, [expected_heading])


def test_coincident_and_cancelled_directions_preserve_heading() -> None:
    """Coincident positions and symmetric repulsion have a finite fallback direction."""
    config = replace(CONTROLLED, population=3)
    for positions in (
        [[20.0, 20.0], [20.0, 20.0], [20.0, 20.0]],
        [[20.0, 20.0], [20.5, 20.0], [19.5, 20.0]],
    ):
        model = Simulation(
            config, positions=np.array(positions), headings=np.deg2rad([43, 90, -90])
        )
        result = model.advance()
        assert np.rad2deg(result.headings[0]) == pytest.approx(43)
        assert np.isfinite(result.positions).all()


def test_repeatability_includes_directional_noise() -> None:
    """Two seeded model instances have identical trajectories."""
    config = replace(DEFAULTS, population=20)
    first = Simulation(config)
    second = Simulation(config)
    other = Simulation(replace(config, seed=config.seed + 1))
    assert not np.array_equal(first.snapshot.positions, other.snapshot.positions)
    for _ in range(20):
        np.testing.assert_array_equal(
            first.advance().positions, second.advance().positions
        )
        np.testing.assert_array_equal(first.snapshot.headings, second.snapshot.headings)


def test_reject_invalid_controlled_positions() -> None:
    """Reject an array with non-finite coordinates."""
    with pytest.raises(ValueError, match="finite coordinate"):
        Simulation(replace(CONTROLLED, population=1), positions=np.array([[np.nan, 0]]))
