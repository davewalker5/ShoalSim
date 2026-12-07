"""Predator boundary handling and local direct avoidance in Cartesian BL."""

import numpy as np

from shoalsim.model.configuration import Boundary, Configuration
from shoalsim.model.state import FloatArray


def resolve_predator_axis(
    coordinate: float, velocity: float, extent: float, boundary: Boundary
) -> tuple[float, float]:
    """Apply a periodic wrap or reflect a predator at an arena edge.

    :param coordinate: Unbounded coordinate in BL.
    :param velocity: Signed component of velocity in BL/s.
    :param extent: Axis length in BL.
    :param boundary: Arena edge rule.
    :return: Bounded coordinate and post-boundary velocity component.
    """
    # Crossing a periodic edge changes where the predator appears without
    # changing its direction. Rounding can put it exactly on the far edge.
    if boundary is Boundary.PERIODIC:
        coordinate %= extent
        if coordinate >= extent:
            coordinate = 0.0
    else:
        # Fold the path back into the arena after each wall crossing, even
        # when the predator travels far enough to bounce more than once.
        folded = coordinate % (2 * extent)
        coordinate = min(folded, 2 * extent - folded)

        # At a wall the predator faces back into the arena. Between walls,
        # reverse this velocity component only after an odd number of bounces.
        if folded == 0:
            velocity = abs(velocity)
        elif folded == extent:
            velocity = -abs(velocity)
        elif folded > extent:
            velocity = -velocity

    return coordinate, velocity


def predator_offsets(
    config: Configuration,
    positions: FloatArray,
    predator: tuple[float, float],
) -> FloatArray:
    """Find the displacement from the predator to each fish.

    :param config: Run settings defining the domain and boundary rule.
    :param positions: Fish positions at that step in Cartesian BL.
    :param predator: Predator position at the same step in BL.
    :return: Displacements in BL, using the nearest image in a periodic domain.
    """
    offsets = positions - np.asarray(predator, dtype=float)

    # A fish across a wrapping edge may be closer by going through that edge.
    if config.boundary is Boundary.PERIODIC:
        size = np.array([config.width, config.height])
        offsets -= size * np.rint(offsets / size)

    return offsets


def avoidance_steering(
    config: Configuration,
    positions: FloatArray,
    directions: FloatArray,
    predator: tuple[float, float],
) -> FloatArray:
    """Evaluate P1–P3 for each fish at the start of a synchronous update.

    :param config: Run settings defining the detection radius and response curve.
    :param positions: Fish positions in Cartesian BL.
    :param directions: Current Cartesian unit headings, used at coincidence.
    :param predator: Predator position at the same step in BL.
    :return: Dimensionless weighted steering vectors, one per fish.
    """
    # P1 measures the distance from the predator to each fish independently.
    offsets = predator_offsets(config, positions, predator)
    distances = np.hypot(offsets[:, 0], offsets[:, 1])

    # P2 points directly away from the predator. If both occupy the same
    # position, use the fish's current heading because there is no direction away.
    away = np.divide(
        offsets,
        distances[:, None],
        out=directions.copy(),
        where=distances[:, None] > 0,
    )

    # P3 gives no weight at or beyond the detection radius. Inside it, the
    # exponent shapes how quickly the response strengthens as distance closes.
    proximity = np.maximum(0, 1 - distances / config.predator_detection_radius)
    weight = config.predator_avoidance_weight * (
        proximity**config.predator_avoidance_exponent
    )
    return weight[:, None] * away
