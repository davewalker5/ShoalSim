"""Measure a fixed set of recording-order fish indices through time."""

from collections import Counter
from dataclasses import dataclass, replace
from math import isclose, isfinite

import numpy as np

from shoalsim.analysis.cohort_coordinates import (
    POSITION_TOLERANCE_BL,
    centroid,
    link_positions,
    local_positions,
)
from shoalsim.analysis.measurement import Measurements, measure
from shoalsim.model.configuration import Boundary
from shoalsim.model.state import Snapshot
from shoalsim.persistence.recording import RunRecording

TIME_TOLERANCE = 1e-9


@dataclass(frozen=True)
class CohortSample:
    """Measurements at a recorded time in seconds, with centroid in BL."""

    time: float
    metrics: Measurements
    centre: tuple[float | None, float | None]
    groups: dict[str, int] | None
    assignments: dict[int, str] | None = None
    pair_separation_bl: float | None = None
    pair_heading_difference_deg: float | None = None
    trajectory_segment: int | None = None
    spatial_issue: str | None = None
    interval_issue: str | None = None
    spatially_unwrapped: bool = False


@dataclass(frozen=True)
class GroupContext:
    """Workbook assignments keyed by simulation step and zero-based fish ID."""

    assignments: dict[int, dict[int, str]]
    encounter_distance: float
    group_distance: float
    schema_version: int


def recorded_time(recording: RunRecording, step: int) -> float:
    """Convert a recorded step to seconds using the simulation timestep.

    :param recording: Source of the timestep in seconds.
    :param step: Recorded simulation step.
    :return: Recorded time in seconds.
    """
    return step * recording.config.time_step


def same_time(first: float, second: float) -> bool:
    """Compare times using a small absolute tolerance in seconds.

    :param first: First simulation time.
    :param second: Second simulation time.
    :return: Whether the times agree within recording precision.
    """
    return isclose(first, second, rel_tol=0, abs_tol=TIME_TOLERANCE)


def interval_samples(
    recording: RunRecording, start: float, end: float
) -> tuple[Snapshot, ...]:
    """Resolve an inclusive interval on the recording's native time axis.

    :param recording: Run containing the samples.
    :param start: Requested start in seconds.
    :param end: Requested end in seconds.
    :return: Recorded samples in the requested interval.
    :raises ValueError: The interval is invalid, out of range or empty.
    """
    if not isfinite(start) or not isfinite(end) or start > end:
        raise ValueError("Cohort interval requires finite times with start <= end.")

    first = recorded_time(recording, recording.samples[0].step)
    last = recorded_time(recording, recording.samples[-1].step)
    if (start < first and not same_time(start, first)) or (
        end > last and not same_time(end, last)
    ):
        raise ValueError(
            f"Cohort interval lies outside recorded time {first:g}–{last:g} s."
        )

    samples = tuple(
        sample
        for sample in recording.samples
        if (
            start <= (time := recorded_time(recording, sample.step)) <= end
            or same_time(time, start)
            or same_time(time, end)
        )
    )
    if not samples:
        raise ValueError("Cohort interval contains no recorded samples.")

    return samples


def group_members(
    recording: RunRecording, context: GroupContext, group: str, at: float
) -> tuple[tuple[int, ...], float]:
    """Resolve a group's membership once, at an actual recorded instant.

    :param recording: Source of the sample time axis.
    :param context: Validated group assignments for the recording.
    :param group: Persistent group label, such as G56.
    :param at: Requested snapshot time in seconds.
    :return: Sorted member IDs and actual recorded time in seconds.
    :raises ValueError: The sample or group is unavailable at the requested time.
    """
    for sample in recording.samples:
        time = recorded_time(recording, sample.step)
        if same_time(time, at):
            assignments = context.assignments.get(sample.step, {})
            members = tuple(
                sorted(fish for fish, label in assignments.items() if label == group)
            )
            if not members:
                raise ValueError(f"Group {group!r} is not present at {time:g} s.")

            return members, time

    raise ValueError(f"Group selection time {at:g} s is not a recorded sample.")


def _pair_heading_difference(first: float, second: float) -> float:
    """Measure the smaller angle between two headings.

    :param first: First fish's heading in degrees.
    :param second: Second fish's heading in degrees.
    :return: Unsigned separation between the headings in degrees, from 0 to 180.
    """
    difference = second - first

    # Headings just either side of the angle seam are almost aligned. Reduce
    # the difference to the shortest signed arc before taking its magnitude.
    return abs((difference + 180) % 360 - 180)


def measure_cohort(
    recording: RunRecording,
    samples: tuple[Snapshot, ...],
    members: tuple[int, ...],
    encounter_distance: float,
    context: GroupContext | None = None,
) -> list[CohortSample]:
    """Measure each sample using only the fixed cohort's fish and centre.

    :param recording: Run supplying arena geometry and the timestep.
    :param samples: Recorded snapshots with validated individual states.
    :param members: Unique zero-based fish IDs.
    :param encounter_distance: Exclusive close encounter threshold in BL.
    :param context: Optional validated workbook assignments.
    :return: Measurements in recorded sample order.
    :raises ValueError: Fish IDs, sample states or sample ordering are invalid.
    """
    if (
        not members
        or len(set(members)) != len(members)
        or any(
            type(fish) is not int or not 0 <= fish < recording.config.population
            for fish in members
        )
    ):
        raise ValueError("Cohort requires unique fish IDs within the recording.")

    ordered_members = sorted(members)
    indices = np.array(ordered_members, dtype=int)
    config = recording.config
    periodic_size = (
        np.array([config.width, config.height], dtype=float)
        if config.boundary is Boundary.PERIODIC
        else None
    )
    maximum_speed = config.escape_speed if config.escape_speed_enabled else config.speed
    previous_positions = None
    previous_step = None
    segment = 0
    result = []
    for sample in samples:
        if (
            len(sample.positions) != config.population
            or len(sample.headings) != config.population
            or (config.escape_speed_enabled and sample.speeds is None)
            or (sample.speeds is not None and len(sample.speeds) != config.population)
        ):
            raise ValueError(f"Incomplete fish states at step {sample.step}.")

        interval_issue = None
        if previous_step is not None:
            step_count = sample.step - previous_step
            if step_count <= 0:
                raise ValueError("Cohort sample times must be strictly increasing.")

            if step_count > recording.interval:
                interval_issue = "gap in recorded samples"

        cohort = Snapshot(
            sample.positions[indices],
            sample.headings[indices],
            sample.step,
            speeds=sample.speeds[indices] if sample.speeds is not None else None,
        )
        metrics = measure(cohort, config, encounter_distance)
        positions = cohort.positions
        spatial_issue = None
        if periodic_size is not None:
            positions = local_positions(positions, periodic_size)
            if positions is None:
                spatial_issue = "no unambiguous compact periodic cohort image"

                # Shortest pair distances, headings and speeds need no common
                # image. Spread and circulation both depend on a common centre.
                metrics = replace(
                    metrics, rotational_order=None, radius_of_gyration=None
                )
            elif previous_positions is not None and interval_issue is None:
                linked, interval_issue = link_positions(
                    previous_positions,
                    positions,
                    periodic_size,
                    maximum_speed * step_count * config.time_step,
                )
                if linked is not None:
                    positions = linked

        if positions is None or (
            previous_step is not None and previous_positions is None
        ):
            interval_issue = (
                interval_issue or "periodic centroid unavailable at an endpoint"
            )

        if positions is not None and (not result or interval_issue is not None):
            segment += 1

        # For two fish, each fish is the other's nearest neighbour. The mean
        # of those identical distances is the pair's shortest separation.
        pair_separation = None
        pair_angle = None
        if len(indices) == 2:
            pair_separation = metrics.mean_nearest_neighbour_distance
            first, second = np.degrees(cohort.headings)
            pair_angle = _pair_heading_difference(float(first), float(second))

        assignments = None
        if context is not None:
            detected = context.assignments.get(sample.step, {})
            assignments = {
                fish: detected.get(fish, "ungrouped") for fish in ordered_members
            }

        result.append(
            CohortSample(
                time=recorded_time(recording, sample.step),
                metrics=metrics,
                centre=centroid(positions) if positions is not None else (None, None),
                groups=dict(Counter(assignments.values()))
                if assignments is not None
                else None,
                assignments=assignments,
                pair_separation_bl=pair_separation,
                pair_heading_difference_deg=pair_angle,
                trajectory_segment=segment if positions is not None else None,
                spatial_issue=spatial_issue,
                interval_issue=interval_issue if previous_step is not None else None,
                spatially_unwrapped=(
                    positions is not None
                    and bool(
                        np.any(
                            np.abs(positions - cohort.positions) > POSITION_TOLERANCE_BL
                        )
                    )
                ),
            )
        )
        previous_positions = positions
        previous_step = sample.step

    return result
