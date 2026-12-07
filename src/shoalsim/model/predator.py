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
    if boundary is Boundary.PERIODIC:
        coordinate %= extent
        if coordinate >= extent:
            coordinate = 0.0
    else:
        # Folding the proposed position gives specular wall bounces.
        folded = coordinate % (2 * extent)
        coordinate = min(folded, 2 * extent - folded)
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
    offsets = predator_offsets(config, positions, predator)
    distances = np.hypot(offsets[:, 0], offsets[:, 1])

    away = np.divide(
        offsets,
        distances[:, None],
        out=directions.copy(),
        where=distances[:, None] > 0,
    )
    proximity = np.maximum(0, 1 - distances / config.predator_detection_radius)
    weight = config.predator_avoidance_weight * (
        proximity**config.predator_avoidance_exponent
    )
    return weight[:, None] * away
