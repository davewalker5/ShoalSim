"""Read and validate the analyser v4 evidence contract."""

import json
from dataclasses import dataclass
from hashlib import sha256
from math import isclose, isfinite
from pathlib import Path
from typing import Any

from shoalsim.experiment.milestones import MilestoneSettings

type Record = dict[str, Any]
type MetricKey = tuple[str, str]

SCHEMA_VERSION = 1
ANALYSER_VERSION = 4
STATISTICS = ("Mean", "Minimum", "Maximum", "Population SD")
ANALYTICAL_RULES = frozenset(
    ("run-mean-range/v1", "sampled-persistence/v1", "shared-group-episodes/v1")
)
UNIT_INTERVAL_TOLERANCE = 1e-12
DISTANCE = "mean_nearest_neighbour_distance"


@dataclass(frozen=True)
class Evidence:
    """Validated source evidence with indexed run and statistic identities."""

    source: Record
    digest: str
    runs: dict[str, Record]
    milestones: dict[str, Record]
    dynamics: dict[str, Record]
    windows: dict[str, Record]
    statistics: dict[str, int]


def _require(condition: bool, location: str) -> None:
    """Reject evidence that violates a required contract.

    :param condition: Whether the evidence meets the contract.
    :param location: Evidence location and validation expectation.
    :raises ValueError: The contract was violated.
    """
    if not condition:
        raise ValueError(f"Invalid analysis results: {location}.")


def _check_finite(value: object, location: str) -> None:
    """Reject non-finite JSON numbers, including those in provenance.

    :param value: Decoded JSON node.
    :param location: Path to the node.
    """
    if type(value) in (int, float):
        _require(isfinite(value), f"{location} must be finite")
    elif isinstance(value, dict):
        for key, item in value.items():
            _check_finite(item, f"{location}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _check_finite(item, f"{location}[{index}]")


def _index(rows: list[Record], field: str) -> dict[str, Record]:
    """Index source rows by unique identity.

    :param rows: Serialized rows.
    :param field: Identity field.
    :return: Rows keyed by identity.
    """
    _require(isinstance(rows, list), f"{field} rows must be an array")
    indexed = {}
    for row in rows:
        identity = row[field]
        _require(
            isinstance(identity, str) and bool(identity) and identity not in indexed,
            f"{field} must be unique and non-empty ({identity!r})",
        )
        indexed[identity] = row

    return indexed


def metric_key(item: Record) -> MetricKey:
    """Identify a metric by field and measurement basis.

    :param item: Source row containing a measurement.
    :return: Field and basis pair.
    """
    measurement = item["measurement"]
    return measurement["field"], measurement["basis"]


def _check_metrics(rows: list[Record], location: str) -> None:
    """Validate measurement descriptors and guard against ambiguous identities.

    :param rows: Source rows containing measurement descriptors.
    :param location: Source section for diagnostics.
    """
    keys = set()
    for row in rows:
        field, basis = key = metric_key(row)
        measure = row["measurement"]
        _require(
            all(
                isinstance(value, str) and value
                for value in (field, basis, measure["label"])
            )
            and key not in keys,
            f"{location} has an invalid or duplicate metric {key}",
        )
        unit = "BL" if field == DISTANCE else "unitless"
        _require(measure["unit"] == unit, f"{location} {key} must use {unit}")
        keys.add(key)


def _number(value: object) -> bool:
    """Recognise a numeric evidence value, excluding JSON booleans.

    :param value: Decoded scalar.
    :return: Whether the value is a number.
    """
    return type(value) in (int, float)


def _interval(start: float, end: float, coverage: list[float], label: str) -> None:
    """Check that a time interval lies within the recorded time axis.

    :param start: First timestamp in seconds.
    :param end: Last timestamp in seconds.
    :param coverage: Start and end of recording coverage in seconds.
    :param label: Evidence location.
    """
    _require(
        _number(start) and _number(end) and coverage[0] <= start <= end <= coverage[1],
        f"{label} must be ordered within recording coverage",
    )


def _check_series(run: Record) -> None:
    """Check trajectory alignment, time ordering and availability.

    :param run: One serialized run.
    """
    label = f"run {run['id']}"
    start, end = run["coverage_s"]
    _interval(start, end, [0, end], f"{label} coverage")
    cadence = run["sample_interval_s"]
    _require(
        cadence is None or (_number(cadence) and cadence > 0),
        f"{label} sample interval must be positive when available",
    )
    _require(
        isinstance(run["warnings"], list)
        and all(isinstance(warning, str) for warning in run["warnings"]),
        f"{label} warnings must be strings",
    )
    _require(isinstance(run["sources"]["workbook"], str), f"{label} workbook reference")
    _require(
        type(run["export_schema"]) is int
        and (run["metrics_version"] is None or type(run["metrics_version"]) is int),
        f"{label} workbook versions must be integers when available",
    )
    _check_metrics(run["series"], label)

    # Each sample must keep its timestamp and workbook row, even when its
    # measurement is unavailable.
    for series in run["series"]:
        times, values, rows = (series[key] for key in ("times", "values", "rows"))
        _require(
            len(times) == len(values) == len(rows), f"{label} series lengths differ"
        )
        _require(
            all(_number(time) and start <= time <= end for time in times)
            and all(left < right for left, right in zip(times, times[1:])),
            f"{label} series timestamps must increase within coverage",
        )
        _require(
            all(type(row) is int and row >= 2 for row in rows),
            f"{label} worksheet rows must be data row numbers",
        )

        # Order measures and fractions are bounded by one. Distances use the
        # simulation spatial units and can exceed that bound.
        is_distance = series["measurement"]["field"] == DISTANCE
        _require(
            all(
                value is None
                or (
                    _number(value)
                    and value >= 0
                    and (is_distance or value <= 1 + UNIT_INTERVAL_TOLERANCE)
                )
                for value in values
            ),
            f"{label} has invalid measurement values",
        )


def _check_milestones(run: Record, milestones: Record, settings: Record) -> None:
    """Validate references and chronology used in milestone interpretation.

    :param run: Recorded time coverage and trajectories.
    :param milestones: Source milestone rows for the run.
    :param settings: Effective analyser thresholds.
    """
    label = f"run {run['id']} milestones"
    coverage = run["coverage_s"]
    _check_metrics(milestones["trajectories"], label)
    series = {metric_key(item): item for item in run["series"]}
    for trajectory in milestones["trajectories"]:
        samples = series.get(metric_key(trajectory))
        _require(samples is not None, f"{label} refers to an unknown trajectory")
        field, basis = metric_key(trajectory)
        entry = {
            "grouped_fraction": settings["aggregation"],
            "largest_group_fraction": settings["dominant_group"],
        }.get(field)

        # Collective order can have distinct establishment and loss thresholds.
        # Spatial fractions use the same cutoff in both directions.
        if basis == "Group-weighted":
            entry, loss = settings["establishment"], settings["loss"]
        else:
            loss = entry

        _require(
            entry is not None
            and trajectory["threshold"] == entry
            and trajectory["loss_threshold"] == loss,
            f"{label} {field} thresholds differ from milestone_settings",
        )

        # Milestone timestamps and worksheet rows must refer to the same samples
        # in the underlying measurement series.
        coordinates = dict(zip(samples["times"], samples["rows"], strict=True))
        first = trajectory["first"]
        episodes = trajectory["episodes"]
        points = [first] if first is not None else []
        previous = first["time_s"] if first else coverage[0]
        for episode in episodes:
            onset, confirm, end = (
                episode[key] for key in ("onset", "confirmation", "end")
            )
            loss = episode["loss_confirmation"]
            _interval(onset["time_s"], end["time_s"], coverage, label)
            _interval(
                confirm["time_s"],
                confirm["time_s"],
                [onset["time_s"], end["time_s"]],
                label,
            )
            reason = episode["end_reason"]
            _require(
                onset["time_s"] >= previous
                and reason in ("recording end", "missing data", "confirmed loss")
                and (reason == "confirmed loss") == (loss is not None)
                and isclose(episode["duration_s"], end["time_s"] - onset["time_s"])
                and _number(episode["population_sd"])
                and episode["population_sd"] >= 0
                and type(episode["recovery"]) is bool,
                f"{label} has an invalid span",
            )
            points.extend((onset, confirm, end))
            previous = end["time_s"]
            if loss is not None:
                _interval(previous, loss["time_s"], coverage, label)
                points.append(loss)

                # A new span can begin only after the preceding loss is confirmed.
                previous = loss["time_s"]

        _require(
            all(
                _number(point["time_s"])
                and type(point["row"]) is int
                and coordinates.get(point["time_s"]) == point["row"]
                for point in points
            ),
            f"{label} refers to an unknown workbook sample",
        )

        # Distinguish a crossing that failed to persist from a threshold that
        # was never reached and a trajectory with no usable observations.
        valid = sum(value is not None for value in samples["values"])
        expected_status = (
            "established"
            if episodes
            else "not_sustained"
            if first
            else "never_attained"
            if valid
            else "unavailable"
        )
        _require(
            (not episodes or first is not None)
            and trajectory["status"] == expected_status
            and (not first or valid > 0)
            and trajectory["valid_samples"] == valid
            and trajectory["unavailable_samples"] == len(coordinates) - valid
            and 0 <= trajectory["loss_threshold"] <= trajectory["threshold"] <= 1,
            f"{label} has inconsistent status, availability or thresholds",
        )

    # The largest group and the singletons are disjoint parts of the population.
    final = milestones["final_structure"]
    if final is not None:
        _interval(final["time_s"], final["time_s"], coverage, label)
        _require(
            all(
                type(final[key]) is int and final[key] >= 0
                for key in (
                    "population",
                    "groups",
                    "singletons",
                    "largest_group",
                    "row",
                )
            )
            and final["population"] > 0
            and final["largest_group"] + final["singletons"] <= final["population"],
            f"{label} has inconsistent final structure",
        )

    group_order = milestones["group_order"]

    # Workbook event details round times to nine decimal places.
    if group_order is not None:
        for event in group_order["events"]:
            precision = 1e-9
            _interval(
                event["onset_s"],
                event["confirmation_s"],
                [coverage[0] - precision, coverage[1] + precision],
                label,
            )
            _require(isinstance(event["kind"], str), f"{label} rotation event kind")
            _require(
                isinstance(event["group"], str) and type(event["row"]) is int,
                f"{label} has an invalid group rotation reference",
            )


def _check_dynamics(run: Record, dynamics: Record) -> None:
    """Check episode timing, status and links to timeline rows.

    :param run: Run associated with these lifecycle candidates.
    :param dynamics: Source lifecycle evidence.
    """
    label = f"run {run['id']} group dynamics"
    coverage = run["coverage_s"]
    _require(dynamics["coverage_s"] == coverage, f"{label} has inconsistent coverage")
    timeline = dynamics["timeline"]
    for event in timeline or ():
        onset = event["onset_s"]
        check = event["check_s"]
        _interval(onset, check if check is not None else onset, coverage, label)
        _require(
            type(event["initial"]) is bool and type(event["row"]) is int,
            f"{label} has an invalid timeline row",
        )

    # A lifecycle candidate may link structural changes and rotation events.
    # Each reference must resolve to a recorded row of the corresponding kind.
    structural_rows = {event["row"] for event in timeline or ()}
    rotation_rows = {event["row"] for event in dynamics["rotations"] or ()}
    for episode in dynamics["episodes"]:
        start, end = episode["inspection_start_s"], episode["inspection_end_s"]
        _interval(start, end, coverage, label)
        _interval(episode["onset_s"], episode["last_evidence_s"], [start, end], label)
        _require(
            episode["status"] in ("Confirmed", "Transient", "Unverified")
            and isinstance(episode["kind"], str)
            and all(isinstance(group, str) for group in episode["groups"])
            and set(episode["structural_rows"]) <= structural_rows
            and set(episode["rotation_rows"]) <= rotation_rows
            and all(
                type(episode[key]) is bool
                for key in (
                    "starts_at_recording_boundary",
                    "ends_at_recording_boundary",
                )
            )
            and episode["reintegration_observed"] in (True, False, None),
            f"{label} has invalid episode links or status",
        )
        for measurement in episode["measurements"]:
            _interval(measurement["time_s"], measurement["time_s"], [start, end], label)
            _require(
                measurement["group"] in episode["groups"]
                and type(measurement["fish"]) is int
                and measurement["fish"] > 0
                and type(measurement["row"]) is int
                and all(
                    value is None
                    or (_number(value) and 0 <= value <= 1 + UNIT_INTERVAL_TOLERANCE)
                    for value in (measurement["polarisation"], measurement["rotation"])
                ),
                f"{label} has invalid group measurements",
            )

    episodes = dynamics["episodes"]
    candidate = dynamics["recommended"]
    _require(
        candidate is None or candidate in episodes, f"{label} has an unknown candidate"
    )

    # The structural activity rate excludes rotation-only candidates. Missing
    # timeline data leaves the structural count unknown.
    duration = coverage[1] - coverage[0]
    confirmed = (
        sum(
            bool(item["structural_rows"]) and item["status"] == "Confirmed"
            for item in episodes
        )
        if timeline is not None
        else None
    )
    rate = confirmed * 60 / duration if confirmed is not None and duration else None
    _require(
        dynamics["confirmed_lifecycle_count"] == confirmed
        and dynamics["confirmed_lifecycle_per_minute"] == rate
        and dynamics["initial_observations"]
        == (sum(row["initial"] for row in timeline) if timeline is not None else None)
        and dynamics["reintegration_count"]
        == (
            sum(item["reintegration_observed"] is True for item in episodes)
            if timeline is not None
            else None
        ),
        f"{label} has inconsistent counts",
    )


def _check_statistics(values: list[float], order: dict[str, int], label: str) -> None:
    """Check the common descriptive statistics tuple.

    :param values: Statistics in declared order.
    :param order: Index by statistic name.
    :param label: Evidence location.
    """
    _require(
        isinstance(values, list)
        and len(values) == len(order)
        and all(_number(value) for value in values),
        f"{label} statistics",
    )
    low, mean, high, spread = (
        values[order[name]] for name in ("Minimum", "Mean", "Maximum", "Population SD")
    )

    # Allow for floating-point rounding when the mean is close to an extreme.
    _require(
        0 <= low <= high
        and spread >= 0
        and (low <= mean or isclose(low, mean))
        and (mean <= high or isclose(mean, high)),
        f"{label} statistics range",
    )


def _check_window(window: Record, evidence: Evidence) -> None:
    """Verify metric availability, run references and comparable windows.

    :param window: Recorded statistics for one analysis window.
    :param evidence: Validated source runs and declared statistic order.
    """
    name = window["window"]["name"]
    boundary = window["window"]["start_s"]
    expected = None if name == "Full Run" else evidence.source["settling_threshold_s"]
    _require(boundary == expected, f"{name} window has an inconsistent time boundary")
    _check_metrics(window["metrics"], name)
    for metric in window["metrics"]:
        key = metric_key(metric)
        rows = _index(metric["runs"], "run_id")
        _require(rows.keys() == evidence.runs.keys(), f"{name} {key} run references")
        for run_id, row in rows.items():
            label = f"{name} run {run_id} {key}"
            series = next(
                (
                    item
                    for item in evidence.runs[run_id]["series"]
                    if metric_key(item) == key
                ),
                None,
            )
            times = []
            count = None

            # The post-settling window starts strictly after the cutoff. A missing
            # value still occupies a sample in the window.
            if series is not None:
                selected = [
                    (time, value)
                    for time, value in zip(
                        series["times"], series["values"], strict=True
                    )
                    if boundary is None or time > boundary
                ]
                times = [time for time, _ in selected]
                count = sum(value is not None for _, value in selected)

            _require(
                row["sample_count"] == (len(times) if series is not None else None)
                and row["observation_count"] == count
                and row["first_sample_s"] == (times[0] if times else None)
                and row["last_sample_s"] == (times[-1] if times else None)
                and (row["statistics"] is not None) == bool(count),
                f"{label} observation coverage differs from the series",
            )
            if count:
                _check_statistics(row["statistics"], evidence.statistics, label)

        # Cross-run statistics compare run means and require at least two runs
        # with usable observations for this metric.
        aggregate = metric["across_run_means"]
        available = sum(row["statistics"] is not None for row in rows.values())
        _require(
            (aggregate is not None) == (available > 1),
            f"{name} {key} cross-run statistics availability",
        )
        if aggregate is not None:
            _check_statistics(aggregate, evidence.statistics, f"{name} {key}")


def _validate(source: Record, digest: str) -> Evidence:
    """Validate analyser compatibility and sections used by interpretation.

    :param source: Decoded JSON object.
    :param digest: SHA-256 of the input file.
    :return: Indexed evidence for the rules.
    """
    _require(isinstance(source, dict), "expected a JSON object")

    # Check both the data format and the analyser version before interpreting
    # recorded results.
    for field, version in (
        ("schema_version", SCHEMA_VERSION),
        ("analyser_version", ANALYSER_VERSION),
    ):
        actual = source.get(field)
        _require(
            type(actual) is int and actual == version,
            f"unsupported {field} {actual!r}, expected {version}",
        )

    _require(source["time_unit"] == "s", "time_unit must be s")
    _check_finite(source, "$")
    _require(
        isinstance(source["experiment_root"], str)
        and isinstance(source["shoalsim_version"], str)
        and isinstance(source["rules"], list)
        and all(isinstance(rule, str) for rule in source["rules"])
        and _number(source["settling_threshold_s"]),
        "source provenance or settling boundary",
    )
    _require(
        ANALYTICAL_RULES <= set(source["rules"]),
        "missing supported analyser rule identifiers",
    )
    settings = source["milestone_settings"]
    _require(all(_number(value) for value in settings.values()), "milestone settings")
    _require(
        settings.keys()
        == {"aggregation", "dominant_group", "establishment", "loss", "persistence_s"},
        "unexpected or missing milestone settings",
    )
    MilestoneSettings(**settings)
    order = source["statistics_order"]
    _require(
        isinstance(order, list) and sorted(order) == sorted(STATISTICS),
        "unsupported statistics_order",
    )
    runs = _index(source["runs"], "id")
    milestones = _index(source["milestones"], "run_id")
    dynamics = _index(source["group_dynamics"], "run_id")
    validation = source["validation"]
    run_order = validation["run_order"]
    _require(
        bool(runs) and set(run_order) == runs.keys() and len(run_order) == len(runs),
        "validation.run_order must list each included run once",
    )
    _require(
        milestones.keys() == dynamics.keys() == runs.keys(),
        "milestone and dynamics run references must match included runs",
    )
    _require(
        isinstance(validation["common_settings"], dict)
        and isinstance(validation["excluded_runs"], list)
        and all(
            isinstance(values, list) and len(values) == len(runs)
            for values in validation["differing_settings"].values()
        ),
        "validation settings or exclusions",
    )
    windows = _index(
        [{"name": item["window"]["name"], **item} for item in source["windows"]], "name"
    )
    _require(
        windows.keys() == {"Full Run", "Post-Settling"},
        "expected both analysis windows",
    )

    # Keep the declared run order so the interpretation follows the analysis
    # report, regardless of the order in which records were exported.
    evidence = Evidence(
        source,
        digest,
        {run_id: runs[run_id] for run_id in run_order},
        milestones,
        dynamics,
        windows,
        {name: index for index, name in enumerate(order)},
    )
    for run_id, run in evidence.runs.items():
        _check_series(run)
        _check_milestones(run, milestones[run_id], settings)
        _check_dynamics(run, dynamics[run_id])

    # Verify window coverage against the individual series after validating
    # their timestamps and measurement availability.
    for window in windows.values():
        _check_window(window, evidence)

    return evidence


def load_evidence(path: Path) -> Evidence:
    """Read an existing analysis result and validate its interpretation inputs.

    :param path: Path to analysis-results.json.
    :return: Validated and indexed source evidence.
    :raises ValueError: The JSON cannot be decoded or is incompatible.
    :raises OSError: The evidence cannot be read.
    """
    try:
        contents = path.read_bytes()
    except FileNotFoundError as error:
        raise ValueError(
            f"Missing {path}. Run experiment analysis "
            "(--analyse --experiment --experiment-folder <experiment-folder>) "
            "with the same report folder first."
        ) from error

    try:
        return _validate(json.loads(contents), sha256(contents).hexdigest())
    except (
        json.JSONDecodeError,
        UnicodeError,
        KeyError,
        TypeError,
        IndexError,
        AttributeError,
        OverflowError,
        RecursionError,
    ) as error:
        raise ValueError(f"Invalid analysis results in {path}: {error}") from error
