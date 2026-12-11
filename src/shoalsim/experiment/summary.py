"""Discover experiments, compare their conditions and calculate summary statistics."""

from dataclasses import asdict, fields
from math import isfinite
from pathlib import Path
from statistics import mean, pstdev

from shoalsim.experiment.models import (
    DEFAULT_THRESHOLD,
    DEFAULT_WORKBOOK,
    SUMMARY_METRICS,
    ExperimentInput,
    ExperimentSummary,
    Number,
    RunInput,
    Setting,
    Statistics,
    SummaryRow,
)
from shoalsim.experiment.workbook import read_run


def _discover(folder: Path) -> tuple[Path, ...]:
    """Find immediate numbered directories in numerical run order.

    :param folder: Experiment root.
    :return: Run directories retaining the original identifier spelling.
    :raises ValueError: The root has no runs or has ambiguous identifiers.
    :raises OSError: The experiment directory cannot be read.
    """
    runs = {}
    for path in sorted(folder.iterdir()):
        if not (path.name.isascii() and path.name.isdecimal() and path.is_dir()):
            continue

        identifier = int(path.name)
        if identifier in runs:
            raise ValueError(
                f"{folder}: ambiguous run identifiers {runs[identifier].name!r} "
                f"and {path.name!r}"
            )

        runs[identifier] = path

    if not runs:
        raise ValueError(f"{folder}: no numbered run directories")

    return tuple(runs[identifier] for identifier in sorted(runs))


def _conditions(run: RunInput) -> dict[str, Setting]:
    """Describe preset values and observed sampling conditions on one run.

    :param run: A validated source run.
    :return: Named values suitable for comparison across the experiment.
    """
    simulation = run.simulation
    analysis = run.analysis
    values = {
        f"simulation.{name}": value for name, value in asdict(simulation.config).items()
    }
    values.update(
        {
            f"recording.{name}": value
            for name, value in asdict(simulation.recording).items()
        }
    )

    # Compare effective preset defaults as well as explicitly stored values.
    # Density and rotation settings are kept distinct from the summary window.
    values.update(
        {
            f"analysis.{field.name}": getattr(analysis, field.name)
            for field in fields(analysis)
            if field.name != "rotational_order"
        }
    )
    values.update(
        {
            f"analysis.rotational_order.{name}": value
            for name, value in asdict(analysis.rotational_order).items()
        }
    )
    values.update(
        {
            "workbook.start (s)": run.first_time,
            "workbook.end (s)": run.last_time,
            "workbook.sample interval (s)": run.sample_interval,
            "workbook.export schema": run.schema_version,
            "workbook.metrics version": run.metrics_version,
        }
    )
    return values


def load_experiment(
    folder: Path,
    *,
    workbook_name: str = DEFAULT_WORKBOOK,
    threshold: float = DEFAULT_THRESHOLD,
    comparative: bool = False,
    require_summary: bool = True,
) -> ExperimentInput:
    """Validate sources and compare the recorded sampling and preset conditions.

    :param folder: Experiment directory containing numbered run folders.
    :param workbook_name: Common filename of the run analysis workbooks.
    :param threshold: Exclusive lower bound for summary samples in seconds.
    :param comparative: Whether to load additional measurement bases.
    :param require_summary: Whether every legacy metric needs eligible samples.
    :return: Validated inputs and common and differing settings.
    :raises ValueError: An argument or required source is invalid.
    :raises OSError: The experiment directory cannot be read.
    """
    if not isfinite(threshold):
        raise ValueError("threshold must be finite")

    if Path(workbook_name).name != workbook_name or not workbook_name.lower().endswith(
        ".xlsx"
    ):
        raise ValueError(
            "analysis spreadsheet must be an .xlsx filename, without a path"
        )

    runs = tuple(
        read_run(path, workbook_name, comparative=comparative)
        for path in _discover(folder)
    )
    if require_summary:
        for run in runs:
            _summary_samples(run, threshold)

    conditions = tuple(_conditions(run) for run in runs)
    common = {}
    differing = {}
    for key in conditions[0]:
        values = tuple(settings[key] for settings in conditions)
        if all(value == values[0] for value in values):
            common[key] = values[0]
        else:
            differing[key] = values

    # Combining metrics calculated under different definitions would make
    # the experiment statistics incomparable, even with identical presets.
    versions = {run.metrics_version for run in runs} - {None}
    if len(versions) > 1:
        details = ", ".join(f"{run.folder.name}={run.metrics_version}" for run in runs)
        raise ValueError(f"incompatible workbook Metrics versions ({details})")

    return ExperimentInput(threshold, runs, common, differing)


def descriptive_statistics(values: tuple[Number, ...]) -> Statistics:
    """Describe the supplied observations using population standard deviation.

    :param values: At least one eligible observation.
    :return: Mean, minimum, maximum and population standard deviation.
    """
    return mean(values), min(values), max(values), pstdev(values)


def _summary_samples(run: RunInput, threshold: float) -> tuple[tuple[Number, ...], ...]:
    """Select valid group-weighted measurements strictly after settling.

    :param run: Validated recording measurements.
    :param threshold: Settling boundary in simulation seconds.
    :return: Eligible observations per legacy metric.
    :raises ValueError: A required metric has no eligible observations.
    """
    groups = {
        series.measurement.field: series
        for series in run.series
        if series.measurement.basis == "Group-weighted"
    }
    observations = []
    for field, _ in SUMMARY_METRICS:
        series = groups[field]
        samples = tuple(
            value
            for time, value in zip(series.times, series.values, strict=True)
            if time > threshold and value is not None
        )
        if not samples:
            raise ValueError(
                f"{run.workbook}: no {series.column} samples after {threshold:g} s"
            )

        observations.append(samples)

    return tuple(observations)


def summarise(experiment: ExperimentInput) -> ExperimentSummary:
    """Compute the legacy group-weighted summary at full available precision.

    :param experiment: Validated experiment inputs.
    :return: Per-run values and cross-run descriptive statistics.
    """
    rows = []
    run_samples = (
        _summary_samples(run, experiment.threshold) for run in experiment.runs
    )
    for (_, metric), observations in zip(
        SUMMARY_METRICS,
        zip(*run_samples, strict=True),
        strict=True,
    ):
        labels = (
            f"Mean {metric}",
            f"Minimum {metric}",
            f"Maximum {metric}",
            f"{metric} SD",
        )

        # Each run contributes one statistic to each row. Pooling samples would
        # give more weight to runs with more available group measurements.
        run_statistics = (descriptive_statistics(samples) for samples in observations)
        for label, values in zip(
            labels, zip(*run_statistics, strict=True), strict=True
        ):
            rows.append(SummaryRow(label, values, descriptive_statistics(values)))

    return ExperimentSummary(experiment, tuple(rows))
