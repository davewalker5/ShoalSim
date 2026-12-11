"""Compare recorded trajectories using runs as the experimental units."""

from dataclasses import dataclass
from math import isfinite

from shoalsim.experiment.episodes import RunEpisodes, analyse_episodes
from shoalsim.experiment.milestones import (
    MilestoneSettings,
    RunMilestones,
    analyse_milestones,
)
from shoalsim.experiment.models import (
    ExperimentInput,
    Measurement,
    MeasurementSeries,
    Number,
    Statistics,
)
from shoalsim.experiment.summary import descriptive_statistics

COMPARISON_VERSION = 3
RUN_MEAN_RANGE_RULE = "run-mean-range/v1"


@dataclass(frozen=True)
class AnalysisWindow:
    """A selection on the sampled simulation time axis in seconds."""

    name: str
    start_s: float | None = None
    end_s: float | None = None
    include_start: bool = True

    def __post_init__(self) -> None:
        """Reject invalid bounds before applying the selection.

        :raises ValueError: Bounds are non-finite or reversed.
        """
        for bound in (self.start_s, self.end_s):
            if bound is not None and not isfinite(bound):
                raise ValueError("Analysis window bounds must be finite.")

        if self.start_s is not None and self.end_s is not None:
            if self.start_s > self.end_s:
                raise ValueError("Analysis window start must be at or before its end.")

    def includes(self, time: Number) -> bool:
        """Determine whether an observed sample falls within this window.

        :param time: Recorded simulation time in seconds.
        :return: Whether both bounds admit this sample. The upper bound is inclusive.
        """
        if self.start_s is not None and (
            time < self.start_s or (time == self.start_s and not self.include_start)
        ):
            return False

        return self.end_s is None or time <= self.end_s


@dataclass(frozen=True)
class RunStatistics:
    """Coverage and statistics for an individual run and measurement."""

    run_id: str
    sample_count: int | None
    observation_count: int | None
    first_sample_s: Number | None = None
    last_sample_s: Number | None = None
    statistics: Statistics | None = None


@dataclass(frozen=True)
class MeanRange:
    """Descriptive extrema across available run means, including ties."""

    rule: str
    minimum: Number
    minimum_runs: tuple[str, ...]
    maximum: Number
    maximum_runs: tuple[str, ...]
    spread: Number


@dataclass(frozen=True)
class MetricComparison:
    """Comparable statistics for one measurement basis in one window."""

    measurement: Measurement
    runs: tuple[RunStatistics, ...]
    across_run_means: Statistics | None
    finding: MeanRange | None


@dataclass(frozen=True)
class WindowComparison:
    """Results grouped by the exact selection applied to each run."""

    window: AnalysisWindow
    metrics: tuple[MetricComparison, ...]


@dataclass(frozen=True)
class ComparativeAnalysis:
    """Canonical measurements and descriptive results for experiment reporting."""

    experiment: ExperimentInput
    windows: tuple[WindowComparison, ...]
    milestone_settings: MilestoneSettings
    milestones: tuple[RunMilestones, ...]
    episodes: tuple[RunEpisodes, ...]


def _run_statistics(
    run_id: str, series: MeasurementSeries | None, window: AnalysisWindow
) -> RunStatistics:
    """Summarise samples from one run, keeping missing measurements explicit.

    :param run_id: Original numbered run directory name.
    :param series: Measurement series, if exported.
    :param window: Selection in simulated seconds.
    :return: Coverage, valid observation count and descriptive statistics.
    """
    if series is None:
        return RunStatistics(run_id, None, None)

    selected = tuple(
        (time, value)
        for time, value in zip(series.times, series.values, strict=True)
        if window.includes(time)
    )
    values = tuple(value for _, value in selected if value is not None)
    return RunStatistics(
        run_id,
        len(selected),
        len(values),
        selected[0][0] if selected else None,
        selected[-1][0] if selected else None,
        descriptive_statistics(values) if values else None,
    )


def _compare_metric(
    metric: Measurement,
    series_by_run: dict[str, dict[Measurement, MeasurementSeries]],
    window: AnalysisWindow,
) -> MetricComparison:
    """Compare run means for one metric under a common time selection.

    :param metric: Field, units and measurement basis being compared.
    :param series_by_run: Source trajectories keyed by run and measurement.
    :param window: Common requested time selection.
    :return: Individual results and descriptive comparisons where supported.
    """
    runs = tuple(
        _run_statistics(run_id, series.get(metric), window)
        for run_id, series in series_by_run.items()
    )
    means = {
        run.run_id: run.statistics[0] for run in runs if run.statistics is not None
    }
    if len(means) < 2:
        return MetricComparison(metric, runs, None, None)

    # Each run contributes one mean, even when sample counts differ. These
    # extrema describe observed variation without a significance threshold.
    across_runs = descriptive_statistics(tuple(means.values()))
    _, minimum, maximum, _ = across_runs
    finding = MeanRange(
        RUN_MEAN_RANGE_RULE,
        minimum,
        tuple(run_id for run_id, value in means.items() if value == minimum),
        maximum,
        tuple(run_id for run_id, value in means.items() if value == maximum),
        maximum - minimum,
    )
    return MetricComparison(metric, runs, across_runs, finding)


def compare_runs(
    experiment: ExperimentInput,
    *,
    start_s: float | None = None,
    end_s: float | None = None,
    milestone_settings: MilestoneSettings = MilestoneSettings(),
) -> ComparativeAnalysis:
    """Compare full-run, post-settling and optionally bounded measurements.

    :param experiment: Validated experiment and its settling threshold.
    :param start_s: Optional inclusive lower bound for an additional window.
    :param end_s: Optional inclusive upper bound for an additional window.
    :param milestone_settings: Full-run aggregation and order criteria.
    :return: Full-precision comparative results and source references.
    :raises ValueError: The optional window is invalid.
    """
    windows = [
        AnalysisWindow("Full run"),
        AnalysisWindow("Post-settling", experiment.threshold, include_start=False),
    ]
    if start_s is not None or end_s is not None:
        windows.append(AnalysisWindow("Custom interval", start_s, end_s))

    series_by_run = {
        run.folder.name: {series.measurement: series for series in run.series}
        for run in experiment.runs
    }
    metrics = dict.fromkeys(
        metric for series in series_by_run.values() for metric in series
    )
    return ComparativeAnalysis(
        experiment,
        tuple(
            WindowComparison(
                window,
                tuple(
                    _compare_metric(metric, series_by_run, window) for metric in metrics
                ),
            )
            for window in windows
        ),
        milestone_settings,
        tuple(analyse_milestones(run, milestone_settings) for run in experiment.runs),
        tuple(analyse_episodes(run) for run in experiment.runs),
    )
