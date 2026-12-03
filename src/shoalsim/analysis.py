"""Derive behavioural time series and descriptive statistics from a recording."""

from collections.abc import Callable
from concurrent.futures import CancelledError
from dataclasses import dataclass
from pathlib import Path
from threading import Event

import numpy as np

from shoalsim.measurement import METRIC_VERSION, measure
from shoalsim.recording import RunRecording
from shoalsim.state import FloatArray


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
) -> RunAnalysis:
    """
    Measure all recorded samples with their original simulation configuration.

    :param source: Recording path.
    :param recording: Previously loaded recording, or None to read the source.
    :param encounter_distance: Strict encounter threshold in body lengths.
    :param cancelled: Cancellation request checked between snapshots.
    :param progress: Callback receiving percentage completion.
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
    last_percent = -1
    for index, sample in enumerate(recording.samples):
        if cancelled.is_set():
            raise CancelledError()

        # Treat each snapshot as one observation. Use the original arena and
        # model settings, and derive elapsed simulation time from the recorded step.
        measurement = measure(sample, recording.config, encounter_distance)
        times[index] = sample.step * recording.config.time_step
        values[index] = [getattr(measurement, metric.field) for metric in METRICS]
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
    return RunAnalysis(source, recording, encounter_distance, times, values, summaries)


def format_value(value: float | int | None) -> str:
    """
    Format a sample or statistic using the same precision in each view.

    :param value: Value to display, with None or NaN indicating unavailability.
    :return: Numerical text or an explicit unavailable label.
    """
    if value is None or not np.isfinite(value):
        return "Unavailable"

    return f"{value:.12g}"
