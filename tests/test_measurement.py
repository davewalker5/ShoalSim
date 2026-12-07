"""Regression tests for centre-dependent behavioural metrics."""

import numpy as np
import pytest

from shoalsim.analysis.measurement import measure
from shoalsim.model.configuration import Configuration
from shoalsim.model.state import Snapshot


@pytest.mark.parametrize("centre", [(5.0, 5.0), (0.0, 9.0)])
def test_periodic_mill_wider_than_half_the_arena(centre: tuple[float, float]) -> None:
    """
    Measure a coherent mill spanning more than half an arena axis.

    :param centre: Mill centre in BL, including a case that crosses both seams.
    """
    angles = np.arange(4) * np.pi / 2
    offsets = 3 * np.column_stack((np.cos(angles), np.sin(angles)))
    positions = (offsets + centre) % 10
    snapshot = Snapshot(positions, angles + np.pi / 2, 0)
    result = measure(snapshot, Configuration(population=4, width=10, height=10))

    assert result.rotational_order == pytest.approx(1.0)
    assert result.radius_of_gyration == pytest.approx(3.0)


def test_periodic_centre_tie() -> None:
    """Keep centre metrics unavailable when two least-squares centres tie."""
    positions = np.array([[0.0, 5.0], [5.0, 5.0]])
    snapshot = Snapshot(positions, np.zeros(2), 0)
    result = measure(snapshot, Configuration(population=2, width=10, height=10))

    assert result.rotational_order is None
    assert result.radius_of_gyration is None
    assert result.mean_nearest_neighbour_distance == pytest.approx(5.0)
