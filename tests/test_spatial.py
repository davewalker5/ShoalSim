"""Acceptance tests for snapshot-local spatial group identification."""

import numpy as np
import pytest

from shoalsim.model.configuration import Boundary, Configuration
from shoalsim.model.spatial import SpatialGroupSettings, identify_groups
from shoalsim.model.state import Snapshot


def test_transitive_groups_and_isolated_fish() -> None:
    """Keep bridged fish together and report the isolated fish separately."""
    positions = np.array(
        [[1.0, 1.0], [8.0, 8.0], [3.0, 1.0], [8.0, 9.0], [5.0, 1.0], [0.0, 6.0]]
    )
    headings = np.arange(len(positions), dtype=float)
    snapshot = Snapshot(positions.copy(), headings.copy(), 7)
    config = Configuration(boundary=Boundary.ENCLOSED, width=10, height=10)
    settings = SpatialGroupSettings(group_distance=2.0)

    result = identify_groups(snapshot, config, settings)

    assert result.step == 7
    assert result.settings == settings
    assert result.membership == (0, 1, 0, 1, 0, 2)
    assert result.components == ((0, 2, 4), (1, 3), (5,))
    assert result.component_sizes == (3, 2, 1)
    assert result.group_count == 2
    assert result.singleton_count == 1
    assert result.connections == ((0, 2), (1, 3), (2, 4))
    assert identify_groups(snapshot, config, settings) == result

    narrower = identify_groups(snapshot, config, SpatialGroupSettings(1.5))
    assert narrower.components == ((0,), (1, 3), (2,), (4,), (5,))
    assert narrower.connections == ((1, 3),)
    np.testing.assert_array_equal(snapshot.positions, positions)
    np.testing.assert_array_equal(snapshot.headings, headings)


def test_periodic_connectivity_across_both_edges() -> None:
    """Use the nearest image of a fish only in the wraparound arena."""
    positions = np.array([[0.25, 0.25], [9.75, 5.75], [4.0, 2.0]])
    snapshot = Snapshot(positions, np.zeros(3), 0)
    periodic = Configuration(boundary=Boundary.PERIODIC, width=10, height=6)
    enclosed = Configuration(boundary=Boundary.ENCLOSED, width=10, height=6)
    settings = SpatialGroupSettings(0.75)

    assert identify_groups(snapshot, periodic, settings).connections == ((0, 1),)
    assert identify_groups(snapshot, periodic, settings).components == ((0, 1), (2,))
    assert identify_groups(snapshot, enclosed, settings).components == (
        (0,),
        (1,),
        (2,),
    )


def test_empty_population() -> None:
    """Return no groups, singletons or links when there are no fish."""
    snapshot = Snapshot(np.empty((0, 2)), np.empty(0), 0)

    result = identify_groups(snapshot, Configuration())

    assert result.membership == result.components == result.connections == ()
    assert result.group_count == result.singleton_count == 0


@pytest.mark.parametrize("distance", [-1.0, float("inf"), float("nan")])
def test_invalid_group_distance(distance: float) -> None:
    """
    Reject distances that cannot define spatial connectivity.

    :param distance: Invalid group identification distance in BL.
    """
    with pytest.raises(ValueError, match="Group distance"):
        SpatialGroupSettings(distance)
