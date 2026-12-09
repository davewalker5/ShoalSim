"""Derive behavioural time series and descriptive statistics from a recording."""

from collections.abc import Callable
from concurrent.futures import CancelledError
from dataclasses import dataclass
from pathlib import Path
from threading import Event

import numpy as np

from shoalsim.analysis.group_identity import GroupIdentity, GroupIdentityTracker
from shoalsim.analysis.group_measurement import (
    GroupAnalysis,
    WeightedMeans,
    measure_groups,
)
from shoalsim.analysis.measurement import METRIC_VERSION, measure
from shoalsim.analysis.rotational_events import (
    GroupRotation,
    RotationalDetection,
    RotationalSettings,
    RotationSample,
    detect_rotational_order,
)
from shoalsim.analysis.structural_events import StructuralEvent, StructuralEventDetector
from shoalsim.model.spatial import SpatialGroupSettings, identify_groups
from shoalsim.model.state import FloatArray
from shoalsim.persistence.recording import RunRecording


@dataclass(frozen=True)
class Metric:
    """Display information for a measurement field."""

    field: str
    label: str
    unit: str

    @property
    def heading(self) -> str:
        """Return the metric label with units for a table heading."""
        return f"{self.label} ({self.unit})"


METRICS = (
    Metric("polarisation", "Polarisation", "unitless"),
    Metric("rotational_order", "Rotational order", "unitless"),
    Metric("mean_nearest_neighbour_distance", "Mean nearest-neighbour distance", "BL"),
    Metric("radius_of_gyration", "Radius of gyration", "BL"),
    Metric("mean_speed", "Mean speed", "BL/s"),
    Metric("close_encounters", "Close encounters", "pairs"),
)
STRUCTURE_METRICS = (
    Metric("group_count", "Number of groups", "groups"),
    Metric("singleton_count", "Number of singletons", "fish"),
    Metric("grouped_fraction", "Fraction of fish in groups", "unitless"),
    Metric("largest_group_size", "Largest group size", "fish"),
    Metric("mean_group_size", "Mean group size", "fish"),
)
AGGREGATE_METRICS = tuple(
    (
        Metric(metric.field, f"Group-weighted {metric.label.lower()}", metric.unit),
        Metric(
            metric.field, f"Individual-weighted {metric.label.lower()}", metric.unit
        ),
    )
    if metric.field != "close_encounters"
    else (Metric(metric.field, "Within-group close encounters", metric.unit),)
    for metric in METRICS
)
CHART_METRICS = (
    *METRICS,
    *STRUCTURE_METRICS,
    *(metric for pair in AGGREGATE_METRICS for metric in pair),
)
SAMPLE_HEADERS = (
    "Simulation step",
    "Simulation time (s)",
    *(m.heading for m in METRICS),
)


@dataclass(frozen=True)
class Summary:
    """Statistics of valid samples using population standard deviation."""

    valid: int
    unavailable: int
    minimum: float | None = None
    maximum: float | None = None
    mean: float | None = None
    median: float | None = None
    standard_deviation: float | None = None


@dataclass(frozen=True)
class RunAnalysis:
    """Measurements and context for one recording and encounter threshold."""

    source: Path
    recording: RunRecording
    encounter_distance: float
    times: FloatArray
    values: FloatArray
    summaries: tuple[Summary, ...]
    metric_version: int = METRIC_VERSION
    group_settings: SpatialGroupSettings | None = None
    group_values: FloatArray | None = None
    group_history: tuple[GroupIdentity, ...] = ()
    structural_events: tuple[StructuralEvent, ...] = ()
    rotation_samples: tuple[RotationSample, ...] = ()
    rotation: RotationalDetection = RotationalDetection()


def _group_readings(analysis: GroupAnalysis) -> list[float | int | None]:
    """
    Collect chart readings in structure and aggregate metric order.

    :param analysis: Group measurements from one recorded sample.
    :return: Spatial and aggregate readings, including undefined means.
    """
    readings = [getattr(analysis, metric.field) for metric in STRUCTURE_METRICS]
    for metric in METRICS:
        value = getattr(analysis.aggregate, metric.field)
        if isinstance(value, WeightedMeans):
            readings.extend((value.group_weighted, value.individual_weighted))
        else:
            readings.append(value)

    return readings


def _summarise(values: FloatArray) -> Summary:
    """
    Describe the available measurements, using a population denominator.

    :param values: One metric series with NaN marking unavailable samples.
    :return: Counts and descriptive statistics.
    """
    valid = values[np.isfinite(values)]
    unavailable = values.size - valid.size
    if not valid.size:
        return Summary(0, unavailable)

    return Summary(
        valid.size,
        unavailable,
        float(valid.min()),
        float(valid.max()),
        float(valid.mean()),
        float(np.median(valid)),
        float(valid.std(ddof=0)),
    )


def analyse(
    source: Path,
    recording: RunRecording | None,
    encounter_distance: float,
    cancelled: Event,
    progress: Callable[[int], None],
    *,
    group_settings: SpatialGroupSettings | None = None,
    rotation_settings: RotationalSettings = RotationalSettings(),
) -> RunAnalysis:
    """
    Measure all recorded samples with their original simulation configuration.

    :param source: Recording path.
    :param recording: Previously loaded recording, or None to read the source.
    :param encounter_distance: Strict encounter threshold in body lengths.
    :param cancelled: Cancellation request checked between snapshots.
    :param progress: Callback receiving percentage completion.
    :param group_settings: Connectivity settings, or None for population metrics only.
    :param rotation_settings: Criteria for detecting ordered rotational behaviour.
    :return: Recorded times, measurements and summaries.
    :raises CancelledError: Cancellation was requested.
    :raises OSError: The recording could not be read.
    :raises ValueError: The recording or measurement settings are invalid.
    """
    if cancelled.is_set():
        raise CancelledError()

    if recording is None:
        recording = RunRecording.load(source)

    count = len(recording.samples)
    times = np.empty(count)
    values = np.empty((count, len(METRICS)))
    group_values = (
        np.empty((count, len(CHART_METRICS) - len(METRICS)))
        if group_settings is not None
        else None
    )
    tracker = GroupIdentityTracker()
    group_history = []
    rotation_samples = []
    detector = StructuralEventDetector(recording.config.time_step)
    structural_events = []
    last_percent = -1
    for index, sample in enumerate(recording.samples):
        if cancelled.is_set():
            raise CancelledError()

        # Treat each snapshot as one observation. Use the original arena and
        # model settings, and derive elapsed simulation time from the recorded step.
        measurement = measure(sample, recording.config, encounter_distance)
        times[index] = sample.step * recording.config.time_step
        values[index] = [getattr(measurement, metric.field) for metric in METRICS]
        if group_values is not None and group_settings is not None:
            groups = identify_groups(sample, recording.config, group_settings)
            identity = tracker.observe(groups)
            group_history.append(identity)
            structural_events.extend(detector.observe(groups, identity))
            measured = measure_groups(
                sample, recording.config, groups, encounter_distance
            )
            group_values[index] = _group_readings(measured)
            readings = []
            for group in measured.groups:
                group_id = identity.ids[group.component_id]
                if group_id is not None:
                    readings.append(
                        GroupRotation(group_id, group.behaviour.rotational_order)
                    )

            rotation_samples.append(
                RotationSample(sample.step, float(times[index]), tuple(readings))
            )

        percent = (index + 1) * 100 // count
        if percent != last_percent:
            progress(percent)
            last_percent = percent

    if cancelled.is_set():
        raise CancelledError()

    # Describe each metric across its available observations and count gaps
    # separately so undefined readings do not contribute as zeroes.
    summaries = tuple(_summarise(column) for column in values.T)
    times.setflags(write=False)
    values.setflags(write=False)
    if group_values is not None:
        group_values.setflags(write=False)

    events = (*structural_events, *detector.finish())
    samples = tuple(rotation_samples)
    rotation = detect_rotational_order(samples, events, rotation_settings)
    if cancelled.is_set():
        raise CancelledError()

    return RunAnalysis(
        source,
        recording,
        encounter_distance,
        times,
        values,
        summaries,
        group_settings=group_settings,
        group_values=group_values,
        group_history=tuple(group_history),
        structural_events=events,
        rotation_samples=samples,
        rotation=rotation,
    )


def format_value(value: float | int | None) -> str:
    """
    Format a sample or statistic using the same precision in each view.

    :param value: Value to display, with None or NaN indicating unavailability.
    :return: Numerical text or an explicit unavailable label.
    """
    if value is None or not np.isfinite(value):
        return "Unavailable"

    return f"{value:.12g}"
