"""Encode cohort sample series, interval series and analysis metadata."""

import csv
import io
import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import astuple, fields
from itertools import pairwise
from math import isclose
from pathlib import Path

from shoalsim.analysis.cohort import CohortSample
from shoalsim.analysis.cohort_coordinates import POSITION_TOLERANCE_BL
from shoalsim.analysis.cohort_movement import (
    ANGLE_TOLERANCE_DEG,
    CourseChange,
    MovementInterval,
    theoretical_turning_radius,
)
from shoalsim.analysis.run_analysis import METRICS
from shoalsim.model.configuration import Boundary, Configuration

_METRIC_FIELDS = tuple(metric.field for metric in METRICS)
_CENTRE_FIELDS = ("centroid_x_bl", "centroid_y_bl")
_PAIR_FIELDS = ("pair_separation_bl", "pair_heading_difference_deg")
_CHART_NAMES = ("organisation", "trajectory", "course", "pair")


def chart_outputs(output: Path) -> dict[str, Path]:
    """Reserve SVG chart names derived from the cohort CSV destination.

    :param output: Main cohort CSV path.
    :return: Chart paths keyed by chart name.
    """
    return {name: output.with_suffix(f".{name}.svg") for name in _CHART_NAMES}


def cohort_outputs(output: Path, chart_format: str | None = None) -> tuple[Path, ...]:
    """Determine all potential output destinations for collision validation.

    :param output: Main cohort CSV path.
    :param chart_format: Selected chart format, or None for the SVG default.
    :return: Paths for samples, metadata, fish IDs, intervals, turns and any charts.
    """
    paths = (
        output,
        output.with_suffix(".json"),
        output.with_suffix(".fish.txt"),
        output.with_suffix(".movement.csv"),
        output.with_suffix(".turning.csv"),
    )
    return (
        paths if chart_format == "none" else (*paths, *chart_outputs(output).values())
    )


def cohort_csv(samples: Sequence[CohortSample], size: int) -> bytes:
    """Encode observations and detected assignments indexed by simulation time.

    :param samples: Completed cohort measurements.
    :param size: Fixed number of selected fish.
    :return: UTF-8 CSV data.
    """
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    pair_fields = _PAIR_FIELDS if size == 2 else ()
    measure_fields = (*_METRIC_FIELDS, *_CENTRE_FIELDS, *pair_fields)
    writer.writerow(
        (
            "time_s",
            "simulation_step",
            "cohort_size",
            *_METRIC_FIELDS,
            *_CENTRE_FIELDS,
            "group_context",
            "group_counts",
            "unavailable_fields",
            "group_assignments",
            "trajectory_segment",
            "spatial_issue",
            "spatially_unwrapped",
            *pair_fields,
        )
    )
    for sample in samples:
        values = tuple(getattr(sample.metrics, field) for field in _METRIC_FIELDS)
        pair_values = tuple(getattr(sample, field) for field in pair_fields)
        measurements = (*values, *sample.centre, *pair_values)
        unavailable = ", ".join(
            name
            for name, value in zip(measure_fields, measurements, strict=True)
            if value is None
        )
        writer.writerow(
            (
                sample.time,
                sample.metrics.step,
                size,
                *values,
                *sample.centre,
                "unavailable" if sample.groups is None else "available",
                ""
                if sample.groups is None
                else json.dumps(sample.groups, sort_keys=True),
                unavailable,
                "" if sample.assignments is None else json.dumps(sample.assignments),
                sample.trajectory_segment,
                sample.spatial_issue,
                int(sample.spatially_unwrapped),
                *pair_values,
            )
        )

    return stream.getvalue().encode("utf-8")


def rows_csv[Row: (MovementInterval, CourseChange)](
    row_type: type[Row], rows: Sequence[Row]
) -> bytes:
    """Encode interval measurements, leaving unavailable values blank.

    :param row_type: Dataclass that defines the fields even for an empty series.
    :param rows: Recorded or derived rows, in time order.
    :return: UTF-8 CSV data.
    """
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(field.name for field in fields(row_type))
    writer.writerows(astuple(row) for row in rows)
    return stream.getvalue().encode("utf-8")


def _metric_ranges(samples: Sequence[CohortSample]) -> dict[str, dict | None]:
    """Summarise the observed range of each reported sample metric.

    :param samples: Completed cohort sample results.
    :return: Minimum and maximum observations per metric, with null for no data.
    """
    pairs = _PAIR_FIELDS if samples[0].pair_heading_difference_deg is not None else ()
    readings = {
        field: [getattr(sample.metrics, field) for sample in samples]
        for field in _METRIC_FIELDS
    }
    readings.update(
        {field: [getattr(sample, field) for sample in samples] for field in pairs}
    )
    ranges = {}
    for field, values in readings.items():
        available = [value for value in values if value is not None]
        ranges[field] = (
            {"min": min(available), "max": max(available)} if available else None
        )

    return ranges


def _membership_changes(samples: Sequence[CohortSample]) -> list[dict] | None:
    """Summarise changes in individual group assignments between observations.

    :param samples: Cohort sample results in recorded order.
    :return: Observed transition windows, or None when group context is unavailable.
    """
    if samples[0].assignments is None:
        return None

    transitions = []
    for first, second in pairwise(samples):
        changes = [
            {"fish_id": fish, "from": label, "to": second.assignments[fish]}
            for fish, label in first.assignments.items()
            if label != second.assignments[fish]
        ]
        if changes:
            transitions.append(
                {
                    "previous_sample_s": first.time,
                    "observed_at_s": second.time,
                    "changes": changes,
                }
            )

    return transitions


def metadata_details(
    samples: Sequence[CohortSample],
    movement: Sequence[MovementInterval],
    turns: Sequence[CourseChange],
    config: Configuration,
) -> dict:
    """Describe calculation conventions, limitations and summary observations.

    :param samples: A non-empty cohort sample series.
    :param movement: Motion intervals derived from the samples.
    :param turns: Course changes derived from the motion intervals.
    :param config: Validated simulation parameters.
    :return: Metrics, model, summary and warning entries for the metadata.
    """
    issues = Counter(
        issue
        for issue in [
            *(sample.spatial_issue for sample in samples),
            *(row.issue for row in movement),
        ]
        if issue is not None
    )
    warnings = [f"{issue} ({count})" for issue, count in issues.items()]
    if samples[0].groups is None:
        warnings.append(
            "Detected group context unavailable without a run analysis workbook."
        )

    rates = [turn.rate_deg_per_s for turn in turns if turn.rate_deg_per_s is not None]
    peak_rate = max(map(abs, rates), default=None)
    periodic = config.boundary is Boundary.PERIODIC
    return {
        "metrics": {
            "units": {
                **{metric.field: metric.unit for metric in METRICS},
                "time_s": "s",
                **dict.fromkeys(_CENTRE_FIELDS, "BL"),
                **(
                    {
                        "pair_separation_bl": "BL",
                        "pair_heading_difference_deg": "degrees",
                    }
                    if samples[0].pair_heading_difference_deg is not None
                    else {}
                ),
            },
            "boundary": config.boundary.value,
            "arena_size_bl": [config.width, config.height],
            "coordinate_handling": (
                "Local periodic image anchored to lowest fish ID. Samples are linked "
                "when the travel bound gives a unique common shift."
                if periodic
                else "Recorded Cartesian positions"
            ),
            "position_tolerance_bl": POSITION_TOLERANCE_BL,
            "periodic_pair_distances": "Shortest image for each pair",
            "encounter_comparison": "strictly below threshold",
            "rotation_centre": "Arithmetic mean in a common cohort image",
            "mean_speed_source": "recorded speeds"
            if config.escape_speed_enabled
            else "configured speed",
            "unavailable": "Empty metric cells listed in unavailable_fields",
        },
        "movement_conventions": {
            "units": {
                "time": "s",
                "displacement": "BL",
                "velocity": "BL/s",
                "course": "degrees",
                "course_change_rate": "degrees/s",
            },
            "angle_convention": "Counterclockwise from positive x",
            "course_timestamp": "Midpoint of successive sample times",
            "turn_timestamp": "Midpoint of successive course times",
            "course_unwrapping_assumption": (
                "Successive valid centroid courses change by less than 180 degrees. "
                "The recording cannot resolve larger turns. A half-turn or an "
                "unavailable course breaks the sequence."
            ),
            "angle_tolerance_deg": ANGLE_TOLERANCE_DEG,
            "turn_comparison": (
                "Sampled centroid course-change rates are compared with the model's "
                "individual steering limit before boundary reflections."
            ),
        },
        "model_parameters": {
            "repulsion_radius_bl": config.repulsion_radius,
            "orientation_radius_bl": config.orientation_radius,
            "attraction_radius_bl": config.attraction_radius,
            "field_of_view_deg": config.field_of_view,
            "configured_speed_bl_per_s": config.speed,
            "escape_speed_enabled": config.escape_speed_enabled,
            "maximum_speed_bl_per_s": (
                config.escape_speed if config.escape_speed_enabled else config.speed
            ),
            "maximum_turn_rate_deg_per_s": config.turn_rate,
        },
        "summary": {
            "metric_ranges": _metric_ranges(samples),
            "membership_transitions": _membership_changes(samples),
            "spatially_unwrapped_sample_count": sum(
                sample.spatially_unwrapped for sample in samples
            ),
            "trajectory_segments": max(
                (sample.trajectory_segment or 0 for sample in samples), default=0
            ),
            "valid_course_change_count": len(rates),
            "peak_absolute_course_change_rate_deg_per_s": peak_rate,
            "peak_absolute_rate_minus_configured_limit_deg_per_s": (
                peak_rate - config.turn_rate if peak_rate is not None else None
            ),
            "course_changes_above_configured_limit": sum(
                abs(rate) > config.turn_rate
                and not isclose(
                    abs(rate), config.turn_rate, abs_tol=ANGLE_TOLERANCE_DEG
                )
                for rate in rates
            )
            if rates
            else None,
            "theoretical_continuous_turning_radius_bl": theoretical_turning_radius(
                config
            ),
            "turning_radius_basis": "Normal speed during continuous maximum steering",
        },
        "warnings": warnings,
    }
