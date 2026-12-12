"""Derive full-run aggregation and aggregate-order milestones."""

from dataclasses import dataclass
from math import isclose, isfinite, ulp
from statistics import pstdev
from typing import Literal

from shoalsim.experiment.models import (
    GroupOrderEvidence,
    Measurement,
    MeasurementSeries,
    Number,
    RunInput,
    StructureSample,
)

MILESTONE_RULE = "sampled-persistence/v1"
GROUPED = Measurement(
    "grouped_fraction", "Grouped fish fraction", "unitless", "Spatial structure"
)
LARGEST = Measurement(
    "largest_group_fraction", "Largest group fraction", "unitless", "Spatial structure"
)
ORDER_FIELDS = ("polarisation", "rotational_order")


@dataclass(frozen=True)
class MilestoneSettings:
    """Exploratory thresholds for population trajectories and persistence in seconds."""

    aggregation: float = 0.9
    dominant_group: float = 0.5
    establishment: float = 0.7
    loss: float = 0.5
    persistence_s: float = 2.0

    def __post_init__(self) -> None:
        """Reject invalid threshold combinations and persistence durations.

        :raises ValueError: A threshold or duration is outside its supported range.
        """
        if not all(
            0 <= value <= 1
            for value in (
                self.aggregation,
                self.dominant_group,
                self.establishment,
                self.loss,
            )
        ):
            raise ValueError("Milestone thresholds must be between 0 and 1.")

        if self.loss > self.establishment:
            raise ValueError("Order loss threshold must not exceed establishment.")

        if not isfinite(self.persistence_s) or self.persistence_s < 0:
            raise ValueError("Milestone persistence must be finite and non-negative.")


@dataclass(frozen=True)
class Evidence:
    """A recorded sample supporting a threshold crossing or confirmation."""

    time_s: Number
    row: int


@dataclass(frozen=True)
class Episode:
    """An established span and the sampled evidence delimiting it."""

    onset: Evidence
    confirmation: Evidence
    end: Evidence
    end_reason: str
    loss_confirmation: Evidence | None
    recovery: bool
    duration_s: Number
    population_sd: float


@dataclass(frozen=True)
class TrajectoryMilestones:
    """Evidence of attainment and established behaviour for one trajectory."""

    measurement: Measurement
    sheet: str
    column: str
    threshold: float
    loss_threshold: float
    first: Evidence | None
    episodes: tuple[Episode, ...]
    status: Literal["unavailable", "never_attained", "not_sustained", "established"]
    valid_samples: int
    unavailable_samples: int


@dataclass(frozen=True)
class RunMilestones:
    """Behaviour and spatial structure assessed over the full recorded run."""

    run_id: str
    trajectories: tuple[TrajectoryMilestones, ...]
    final_structure: StructureSample | None
    group_order: GroupOrderEvidence | None


def structure_series(run: RunInput) -> tuple[MeasurementSeries, ...]:
    """Derive spatial fractions with all fish, including singletons, as denominator.

    :param run: Run with optional spatial counts.
    :return: Grouped and largest-group fractions on the recorded time axis.
    """
    if not run.structure:
        return ()

    times = tuple(sample.time_s for sample in run.structure)
    rows = tuple(sample.row for sample in run.structure)
    return (
        MeasurementSeries(
            GROUPED,
            "Spatial Structure",
            "Grouped individuals / Population size",
            times,
            rows,
            tuple((s.population - s.singletons) / s.population for s in run.structure),
        ),
        MeasurementSeries(
            LARGEST,
            "Spatial Structure",
            "Largest group size / Population size",
            times,
            rows,
            tuple(s.largest_group / s.population for s in run.structure),
        ),
    )


def _evidence(series: MeasurementSeries, index: int) -> Evidence:
    """Locate the workbook sample supporting a milestone.

    :param series: Source trajectory.
    :param index: Index on the recorded time axis.
    :return: Time in seconds and source row.
    """
    return Evidence(series.times[index], series.rows[index])


def _close(
    series: MeasurementSeries,
    start: tuple[int, int],
    end: int,
    reason: str,
    recovery: bool,
    loss_confirmed: int | None = None,
) -> Episode:
    """Measure duration and variability within a retrospectively established span.

    :param series: Source trajectory.
    :param start: Onset and confirmation indices.
    :param end: Effective loss onset or last valid observation index.
    :param reason: Evidence that bounded the span.
    :param recovery: Whether establishment followed a confirmed loss without a gap.
    :param loss_confirmed: Confirmation index if the span ended through loss.
    :return: Episode measured on the recorded time axis.
    """
    onset, confirmed = start

    # The first low reading of a confirmed loss belongs to the loss interval.
    # Temporary dips that did not confirm loss remain part of established behaviour.
    stop = end + 1 if loss_confirmed is None else end
    values = tuple(value for value in series.values[onset:stop] if value is not None)
    return Episode(
        _evidence(series, onset),
        _evidence(series, confirmed),
        _evidence(series, end),
        reason,
        _evidence(series, loss_confirmed) if loss_confirmed is not None else None,
        recovery,
        series.times[end] - series.times[onset],
        pstdev(values),
    )


def assess_trajectory(
    series: MeasurementSeries,
    entry: float,
    exit_below: float,
    persistence: float,
) -> TrajectoryMilestones:
    """Distinguish threshold crossings from confirmed episodes.

    :param series: Validated consecutive observations on one measurement basis.
    :param entry: Inclusive threshold for establishment.
    :param exit_below: Exclusive threshold for loss.
    :param persistence: Minimum elapsed time between qualifying observations.
    :return: First attainment, episodes and availability.
    """
    first = pending = start = None
    recovery = False
    unavailable = 0
    episodes = []
    for index, (time, value) in enumerate(
        zip(series.times, series.values, strict=True)
    ):
        if value is None:
            # An undefined reading cannot support continuous behaviour or a
            # confirmed loss. Resume assessment from fresh evidence after it.
            if start is not None:
                episodes.append(
                    _close(series, start, index - 1, "missing data", recovery)
                )

            start = pending = None
            recovery = False
            unavailable += 1
            continue

        if first is None and value >= entry:
            first = _evidence(series, index)

        qualifies = value >= entry if start is None else value < exit_below
        if not qualifies:
            pending = None
            continue

        if pending is None:
            pending = index

        # The onset and confirmation must span the duration in simulated seconds.
        # A single sample qualifies only when persistence is set to zero.
        onset = series.times[pending]
        elapsed = time - onset
        if elapsed < persistence and not (
            elapsed > 0
            and isclose(
                elapsed, persistence, rel_tol=0, abs_tol=max(ulp(time), ulp(onset))
            )
        ):
            continue

        if start is None:
            start = (pending, index)
        else:
            episodes.append(
                _close(series, start, pending, "confirmed loss", recovery, index)
            )
            start = None
            recovery = True

        pending = None

    if start is not None:
        episodes.append(
            _close(series, start, len(series.times) - 1, "recording end", recovery)
        )

    valid = len(series.times) - unavailable
    if not valid:
        status = "unavailable"
    elif first is None:
        status = "never_attained"
    elif not episodes:
        status = "not_sustained"
    else:
        status = "established"

    return TrajectoryMilestones(
        series.measurement,
        series.sheet,
        series.column,
        entry,
        exit_below,
        first,
        tuple(episodes),
        status,
        valid,
        unavailable,
    )


def analyse_milestones(run: RunInput, settings: MilestoneSettings) -> RunMilestones:
    """Assess aggregate behaviour separately from the recorded group detector.

    :param run: Validated recording evidence.
    :param settings: Criteria for full-run population trajectories.
    :return: Aggregation and stability evidence for this replicate.
    """
    aggregation = tuple(
        assess_trajectory(series, threshold, threshold, settings.persistence_s)
        for series, threshold in zip(
            structure_series(run), (settings.aggregation, settings.dominant_group)
        )
    )
    order = tuple(
        assess_trajectory(
            series, settings.establishment, settings.loss, settings.persistence_s
        )
        for series in run.series
        if series.measurement.basis == "Group-weighted"
        and series.measurement.field in ORDER_FIELDS
    )
    return RunMilestones(
        run.folder.name,
        (*aggregation, *order),
        run.structure[-1] if run.structure else None,
        run.group_order,
    )
