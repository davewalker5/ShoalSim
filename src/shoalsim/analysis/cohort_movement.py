"""Estimate centroid motion and course changes from recorded cohort samples."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from math import atan2, degrees, hypot, isclose, radians

from shoalsim.analysis.cohort import CohortSample
from shoalsim.analysis.cohort_coordinates import POSITION_TOLERANCE_BL
from shoalsim.model.configuration import Configuration

ANGLE_TOLERANCE_DEG = 1e-9


@dataclass(frozen=True)
class MovementInterval:
    """Centroid motion in BL and seconds, with course measured in degrees."""

    start_s: float
    end_s: float
    midpoint_s: float
    dx_bl: float | None = None
    dy_bl: float | None = None
    vx_bl_per_s: float | None = None
    vy_bl_per_s: float | None = None
    displacement_speed_bl_per_s: float | None = None
    course_deg: float | None = None
    unwrapped_course_deg: float | None = None
    course_segment: int | None = None
    issue: str | None = None


@dataclass(frozen=True)
class CourseChange:
    """A rate in degrees per second between successive course midpoints."""

    start_s: float
    end_s: float
    midpoint_s: float
    change_deg: float | None
    rate_deg_per_s: float | None
    issue: str | None


def _interval(first: CohortSample, second: CohortSample) -> MovementInterval:
    """Calculate displacement and direction for one pair of recorded samples.

    :param first: Earlier sample.
    :param second: Later sample.
    :return: Motion with an explicit issue when displacement or course is unavailable.
    :raises ValueError: Sample times do not strictly increase.
    """
    elapsed = second.time - first.time
    if elapsed <= 0:
        raise ValueError("Cohort sample times must be strictly increasing.")

    interval = MovementInterval(first.time, second.time, first.time + elapsed / 2)
    if second.interval_issue is not None:
        return replace(interval, issue=second.interval_issue)

    first_x, first_y = first.centre
    second_x, second_y = second.centre
    if first_x is None or first_y is None or second_x is None or second_y is None:
        return replace(interval, issue="centroid unavailable at an endpoint")

    # The straight-line displacement records how far the centroid moved
    # along each axis. Dividing by the actual elapsed time gives average
    # velocity. Its length per second is separate from the fish's mean speed.
    dx, dy = second_x - first_x, second_y - first_y
    distance = hypot(dx, dy)
    interval = replace(
        interval,
        dx_bl=dx,
        dy_bl=dy,
        vx_bl_per_s=dx / elapsed,
        vy_bl_per_s=dy / elapsed,
        displacement_speed_bl_per_s=distance / elapsed,
    )
    if distance <= POSITION_TOLERANCE_BL:
        return replace(interval, issue="stationary centroid has no course")

    # Use both components to recover the quadrant. Angles increase
    # counterclockwise from positive x, as for recorded fish headings.
    # The direction describes the whole interval, so plot it at its midpoint.
    return replace(interval, course_deg=degrees(atan2(dy, dx)))


def measure_movement(
    samples: Sequence[CohortSample],
) -> tuple[list[MovementInterval], list[CourseChange]]:
    """Estimate motion and turning, preserving gaps in the course sequence.

    :param samples: Ordered cohort measurements with a validated coordinate history.
    :return: Motion intervals and course changes between their midpoints.
    :raises ValueError: Sample times do not strictly increase.
    """
    intervals = []
    changes = []
    previous = None
    segment = 0
    for first, second in pairwise(samples):
        interval = _interval(first, second)
        change = None
        if interval.course_deg is not None:
            unwrapped = interval.course_deg
            if (
                previous is not None
                and previous.course_deg is not None
                and previous.unwrapped_course_deg is not None
            ):
                # Choose the shorter of the two arcs, assuming that the actual
                # course changes by less than half a turn between observations.
                # For example, +179 to -179 means a +2 degree turn.
                arc = (interval.course_deg - previous.course_deg + 180) % 360 - 180
                if isclose(abs(arc), 180, rel_tol=0, abs_tol=ANGLE_TOLERANCE_DEG):
                    interval = replace(interval, issue="ambiguous half-turn in course")
                else:
                    change = arc
                    unwrapped = previous.unwrapped_course_deg + change

            # A missing course or ambiguous half-turn starts a new sequence.
            # Its first observed course is still valid without a turning rate.
            if change is None:
                segment += 1

            interval = replace(
                interval, unwrapped_course_deg=unwrapped, course_segment=segment
            )

        if previous is not None:
            elapsed = interval.midpoint_s - previous.midpoint_s

            # The two directions each describe a different sampling interval.
            # Divide by the time between their midpoints, and place the rate
            # halfway between those midpoints. Clockwise rates are negative.
            changes.append(
                CourseChange(
                    previous.midpoint_s,
                    interval.midpoint_s,
                    previous.midpoint_s + elapsed / 2,
                    change,
                    change / elapsed if change is not None else None,
                    None
                    if change is not None
                    else (interval.issue or previous.issue or "course unavailable"),
                )
            )

        intervals.append(interval)
        previous = interval

    return intervals, changes


def theoretical_turning_radius(config: Configuration) -> float | None:
    """Calculate the model's nominal continuous turning radius in BL.

    :param config: Model settings containing normal speed and maximum steering rate.
    :return: Radius at normal speed, or None if there is no nonzero circular motion.
    """
    if config.speed <= 0 or config.turn_rate <= 0:
        return None

    # Travelling in a circle covers one radius of arc length per radian turned.
    # Divide the normal swimming speed by radians per second to get the radius.
    # This reference assumes constant speed and continuous steering at the limit.
    return config.speed / radians(config.turn_rate)
