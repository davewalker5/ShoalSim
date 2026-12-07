"""Time-weighted spatial occupancy and mean density of recorded fish."""

from itertools import pairwise

import numpy as np

from shoalsim.model.configuration import Boundary
from shoalsim.model.state import FloatArray
from shoalsim.persistence.recording import RunRecording

_BATCH_SIZE = 256


def spatial_maps(
    recording: RunRecording, first: int, last: int, columns: int, rows: int
) -> tuple[FloatArray, FloatArray]:
    """
    Accumulate fish on an equal-area grid spanning the recorded arena.

    Each sample represents the interval from its timestamp to the next sample.
    For a single selected sample, use its instantaneous occupancy and density.
    Periodic coordinates wrap before binning. In an enclosed arena, points on
    the upper edge are included in the last cell. Row zero is the lowest y.

    :param recording: Recorded positions and arena configuration.
    :param first: Zero-based index of the interval's start sample.
    :param last: Zero-based index of the interval's end sample.
    :param columns: Number of cells along x.
    :param rows: Number of cells along y.
    :return: Occupancy fractions and mean fish per squared body length.
    """
    samples = recording.samples[first : last + 1]
    if first == last:
        weights = np.ones(1)
    else:
        durations = np.array(
            [right.step - left.step for left, right in pairwise(samples)], dtype=float
        )
        weights = durations / durations.sum()
        samples = samples[:-1]

    config = recording.config
    extent = np.array([config.width, config.height])
    resolution = np.array([columns, rows])
    cell_count = columns * rows
    occupancy = np.zeros(cell_count)
    density = np.zeros(cell_count)
    for offset in range(0, len(samples), _BATCH_SIZE):
        batch = samples[offset : offset + _BATCH_SIZE]
        positions = np.stack([sample.positions for sample in batch])
        if config.boundary is Boundary.PERIODIC:
            positions = positions % extent

        cells = np.minimum(
            (positions / extent * resolution).astype(int), resolution - 1
        )
        ids = cells[..., 1] * columns + cells[..., 0]
        # Distinguish the same cell in different samples, so occupancy counts
        # each occupied cell just once per sample regardless of fish count.
        ids += np.arange(len(batch))[:, None] * cell_count
        occupied, counts = np.unique(ids, return_counts=True)
        sample_ids, cell_ids = np.divmod(occupied, cell_count)
        occupied_weights = weights[offset + sample_ids]
        occupancy += np.bincount(cell_ids, occupied_weights, minlength=cell_count)
        density += np.bincount(
            cell_ids, occupied_weights * counts, minlength=cell_count
        )

    occupancy = np.clip(occupancy, 0, 1)
    cell_area = (config.width / columns) * (config.height / rows)
    return occupancy.reshape(rows, columns), density.reshape(rows, columns) / cell_area
