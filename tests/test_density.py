"""Verify recorded occupancy and density independently of the heat maps."""

import numpy as np
import pytest

from shoalsim.analysis.density import spatial_maps
from shoalsim.model.configuration import Boundary, Configuration
from shoalsim.model.state import Snapshot
from shoalsim.persistence.recording import RunRecording


def test_spatial_maps_weight_unequal_intervals_and_count_occupied_cells_once() -> None:
    """Weight by elapsed time and divide mean fish count by cell area."""
    config = Configuration(population=2, width=4, height=3, boundary=Boundary.ENCLOSED)
    headings = np.zeros(2)
    samples = (
        Snapshot(np.array([[0, 0], [1, 0]]), headings, 0),
        Snapshot(np.array([[2, 0], [3, 0]]), headings, 1),
        Snapshot(np.array([[0, 0], [2, 0]]), headings, 4),
    )
    recording = RunRecording(config, 1, samples, False)
    occupancy, density = spatial_maps(recording, 0, 2, 2, 1)
    np.testing.assert_allclose(occupancy, [[0.25, 0.75]])
    np.testing.assert_allclose(density, [[0.5 / 6, 1.5 / 6]])

    occupancy, density = spatial_maps(recording, 1, 2, 2, 1)
    np.testing.assert_allclose(occupancy, [[0, 1]])
    np.testing.assert_allclose(density, [[0, 2 / 6]])


@pytest.mark.parametrize(
    ("boundary", "occupied_row", "occupied_column"),
    [(Boundary.ENCLOSED, 1, 1), (Boundary.PERIODIC, 0, 0)],
)
def test_single_sample_bins_far_edge_by_boundary(
    boundary: Boundary, occupied_row: int, occupied_column: int
) -> None:
    """Show instantaneous values and wrap the far edge only in periodic arenas."""
    config = Configuration(population=1, width=4.0, height=2.0, boundary=boundary)
    sample = Snapshot(np.array([[4, 2]]), np.zeros(1), 0)
    recording = RunRecording(config, 1, (sample,), False)

    occupancy, density = spatial_maps(recording, 0, 0, 2, 2)
    expected = np.zeros((2, 2))
    expected[occupied_row, occupied_column] = 1
    np.testing.assert_array_equal(occupancy, expected)
    np.testing.assert_array_equal(density, expected / 2)
