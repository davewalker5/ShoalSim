"""Reconstruct local cohort geometry and link periodic images across samples."""

import numpy as np

from shoalsim.model.state import FloatArray

POSITION_TOLERANCE_BL = 1e-9


def local_positions(positions: FloatArray, arena_size: FloatArray) -> FloatArray | None:
    """Express a compact cohort in one periodic image, anchored to its first fish.

    :param positions: Recorded positions in BL, ordered by fish ID.
    :param arena_size: Width and height in BL.
    :return: Local positions, or None if there is no unambiguous compact image.
    """
    offsets = positions - positions[0]

    # Put each fish in the closest periodic image to the anchor fish. A cohort
    # spanning less than half an axis then has the same pairwise offsets from
    # every anchor. At or beyond half, different cuts can give different shapes.
    local = positions - np.rint(offsets / arena_size) * arena_size
    if np.any(np.ptp(local, axis=0) >= arena_size / 2 - POSITION_TOLERANCE_BL):
        return None

    return local


def link_positions(
    previous: FloatArray,
    current: FloatArray,
    arena_size: FloatArray,
    travel_limit: float,
) -> tuple[FloatArray | None, str | None]:
    """Find a common periodic shift consistent with each fish's travel budget.

    :param previous: Previous local positions in the trajectory's image, in BL.
    :param current: Current local positions in BL, with fish in the same order.
    :param arena_size: Width and height in BL.
    :param travel_limit: Maximum distance one fish could have swum, in BL.
    :return: Linked positions and, if linking failed, the reason.
    """
    offsets = current - previous
    wraps = np.rint(offsets / arena_size)
    shortest = offsets - wraps * arena_size
    distances = np.hypot(shortest[:, 0], shortest[:, 1])
    if np.any(distances > travel_limit + POSITION_TOLERANCE_BL):
        return None, "periodic displacement exceeds configured travel bound"

    # Every other image adds at least one arena length along an axis. The
    # closest alternative changes just one axis in the direction that adds the
    # least distance. If a fish could reach that image, its winding is uncertain.
    horizontal, vertical = np.abs(shortest).T
    alternatives = np.minimum(
        np.hypot(arena_size[0] - horizontal, vertical),
        np.hypot(horizontal, arena_size[1] - vertical),
    )
    if np.any(alternatives <= travel_limit + POSITION_TOLERANCE_BL):
        return None, "multiple periodic displacements fit the configured travel bound"

    # A whole-cohort translation leaves its shape intact. If the fish need
    # different shifts, the two locally compact snapshots cannot be joined
    # as one continuous cohort image.
    if np.any(wraps != wraps[0]):
        return None, "individual periodic displacements require different image shifts"

    return current - wraps[0] * arena_size, None


def centroid(positions: FloatArray) -> tuple[float, float]:
    """Average positions in a common Cartesian image.

    :param positions: Non-empty cohort positions in BL.
    :return: Arithmetic mean x and y in BL.
    """
    x, y = positions.T

    # Every fish contributes equally. For a pair this is exactly its midpoint.
    return float(x.mean()), float(y.mean())
