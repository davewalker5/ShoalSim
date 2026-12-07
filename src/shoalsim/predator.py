"""Prescribed predator motion and local direct avoidance in Cartesian BL."""

from math import atan2, degrees

import numpy as np

from shoalsim.configuration import Boundary, Configuration
from shoalsim.state import FloatArray


def predator_position(config: Configuration, step: int) -> tuple[float, float]:
    """Evaluate the prescribed trajectory independently of fish and random draws.

    :param config: Run settings, including the domain and initial velocity in BL/s.
    :param step: Non-negative count of completed simulation steps.
    :return: Predator coordinates in BL at that step.
    """
    position, _ = _predator_motion(config, step)
    return position


def predator_pose(
    config: Configuration, step: int
) -> tuple[tuple[float, float], float]:
    """Describe where to draw the predator and which way it faces.

    :param config: Run settings defining the prescribed trajectory.
    :param step: Count of completed simulation steps.
    :return: Cartesian coordinates in BL and counterclockwise heading in degrees.
    """
    position, (velocity_x, velocity_y) = _predator_motion(config, step)
    heading = (
        degrees(atan2(velocity_y, velocity_x)) if velocity_x or velocity_y else 0.0
    )
    return position, heading


def _predator_motion(
    config: Configuration, step: int
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Evaluate the prescribed position and velocity after any wall bounce.

    :param config: Domain and prescribed motion settings.
    :param step: Count of completed simulation steps.
    :return: Cartesian position in BL and velocity in BL/s.
    """
    time = step * config.time_step
    coordinates = []
    velocities = []
    for extent, start_percent, velocity in (
        (config.width, config.predator_x_percent, config.predator_velocity_x),
        (config.height, config.predator_y_percent, config.predator_velocity_y),
    ):
        coordinate = extent * (start_percent / 100) + velocity * time
        if config.boundary is Boundary.PERIODIC:
            coordinate %= extent
            if coordinate >= extent:
                coordinate = 0.0
        else:
            # Folding the straight trajectory gives specular wall bounces.
            folded = coordinate % (2 * extent)
            coordinate = min(folded, 2 * extent - folded)
            if folded == 0:
                velocity = abs(velocity)
            elif folded == extent:
                velocity = -abs(velocity)
            elif folded > extent:
                velocity = -velocity

        coordinates.append(coordinate)
        velocities.append(velocity)

    return (coordinates[0], coordinates[1]), (velocities[0], velocities[1])


def predator_offsets(
    config: Configuration, step: int, positions: FloatArray
) -> FloatArray:
    """Find the displacement from the predator to each fish.

    :param config: Run settings defining the trajectory and boundary rule.
    :param step: Completed simulation steps at which to evaluate the trajectory.
    :param positions: Fish positions at that step in Cartesian BL.
    :return: Displacements in BL, using the nearest image in a periodic domain.
    """
    offsets = positions - predator_position(config, step)
    if config.boundary is Boundary.PERIODIC:
        size = np.array([config.width, config.height])
        offsets -= size * np.rint(offsets / size)

    return offsets


def avoidance_steering(
    config: Configuration,
    step: int,
    positions: FloatArray,
    directions: FloatArray,
) -> FloatArray:
    """Evaluate P1–P3 for each fish at the start of a synchronous update.

    :param config: Run settings defining the detection radius and response curve.
    :param step: Completed simulation steps at which to evaluate the trajectory.
    :param positions: Fish positions in Cartesian BL.
    :param directions: Current Cartesian unit headings, used at coincidence.
    :return: Dimensionless weighted steering vectors, one per fish.
    """
    offsets = predator_offsets(config, step, positions)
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
