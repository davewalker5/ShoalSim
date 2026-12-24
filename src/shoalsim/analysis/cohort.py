"""Measure a fixed set of recording-order fish indices through time."""

from collections import Counter
from dataclasses import dataclass
from math import isclose, isfinite

import numpy as np

from shoalsim.analysis.measurement import (
    Measurements,
    group_centre_coordinates,
    measure,
)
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
    :raises ValueError: The cohort has invalid IDs or duplicates.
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

    indices = np.array(sorted(members), dtype=int)
    config = recording.config
    periodic_size = (
        np.array([config.width, config.height], dtype=float)
        if config.boundary is Boundary.PERIODIC
        else None
    )
    result = []
    for sample in samples:
        cohort = Snapshot(
            sample.positions[indices],
            sample.headings[indices],
            sample.step,
            speeds=sample.speeds[indices] if sample.speeds is not None else None,
        )
        metrics = measure(cohort, config, encounter_distance)
        centre = group_centre_coordinates(cohort.positions, periodic_size)
        groups = None
        if context is not None:
            assignments = context.assignments.get(sample.step, {})
            groups = dict(
                Counter(assignments.get(fish, "ungrouped") for fish in members)
            )

        result.append(
            CohortSample(recorded_time(recording, sample.step), metrics, centre, groups)
        )

    return result
