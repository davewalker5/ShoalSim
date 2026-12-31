"""Run a recorded cohort comparison and publish its numerical and SVG outputs."""

import argparse
import json
import logging
from collections import Counter
from dataclasses import asdict, dataclass
from itertools import chain
from pathlib import Path

from shoalsim.analysis.cohort import TIME_TOLERANCE
from shoalsim.analysis.cohort_comparison import (
    DIRECTION_TOLERANCE,
    DISTANCE_RECONCILIATION_BL,
    RATE_RECONCILIATION_BL_PER_S,
    RECONCILIATION_RELATIVE_TOLERANCE,
    SPEED_TOLERANCE_BL_PER_S,
    Comparison,
    ComparisonInterval,
    ComparisonSample,
    compare_cohorts,
)
from shoalsim.analysis.cohort_comparison_charts import (
    CHART_NAMES,
    ComparisonLabels,
    render_comparison_charts,
)
from shoalsim.analysis.cohort_comparison_summary import (
    CumulativeContribution,
    cumulative_contributions,
    distance_extreme,
    summarise_period,
)
from shoalsim.analysis.cohort_coordinates import POSITION_TOLERANCE_BL
from shoalsim.cohort_cli import (
    CohortInputs,
    cohort_payloads,
    load_cohort_inputs,
    resolve_members,
    selection_options,
    source_metadata,
)
from shoalsim.cohort_export import cohort_outputs, rows_csv
from shoalsim.persistence.write_atomic import write_atomically

_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class ComparisonOutputs:
    """Potential destinations for one complete comparison export."""

    samples: Path
    intervals: Path
    cumulative: Path
    metadata: Path
    cohort_a: Path
    cohort_b: Path
    charts: dict[str, Path]


def _output_paths(output: Path, chart_format: str | None) -> ComparisonOutputs:
    """Derive the export filenames from a single CSV destination.

    :param output: Main comparison sample CSV.
    :param chart_format: SVG by default, or none for data-only export.
    :return: Main comparison files and individual cohort CSV base paths.
    """
    return ComparisonOutputs(
        output,
        output.with_suffix(".intervals.csv"),
        output.with_suffix(".cumulative.csv"),
        output.with_suffix(".json"),
        output.with_suffix(".a.csv"),
        output.with_suffix(".b.csv"),
        {name: output.with_suffix(f".{name}.svg") for name in CHART_NAMES}
        if chart_format != "none"
        else {},
    )


def comparison_outputs(output: Path, chart_format: str | None) -> tuple[Path, ...]:
    """List every comparison export path for input and output collision checks.

    :param output: Main comparison sample CSV.
    :param chart_format: Selected format for the comparative charts.
    :return: Comparison outputs and all numerical outputs for each cohort.
    """
    paths = _output_paths(output, chart_format)
    return (
        paths.samples,
        paths.intervals,
        paths.cumulative,
        paths.metadata,
        *paths.charts.values(),
        *cohort_outputs(paths.cohort_a, "none"),
        *cohort_outputs(paths.cohort_b, "none"),
    )


def _cohort_reference(label: str, output: Path, metadata: dict) -> dict:
    """List the individual outputs with the cohort's metric and membership summary.

    :param label: Descriptive name for this cohort.
    :param output: Individual cohort's sample CSV path.
    :param metadata: Companion metadata for that individual cohort.
    :return: Fixed membership, provenance, numerical files and individual summary.
    """
    return {
        "label": label,
        "fish_ids": metadata["fish_ids"],
        "size": metadata["cohort_size"],
        "selection": metadata["selection"],
        "fish_file": metadata["fish_file"],
        "metadata": output.with_suffix(".json").name,
        "outputs": metadata["outputs"],
        "metric_ranges": metadata["summary"]["metric_ranges"],
        "membership_transitions": metadata["summary"]["membership_transitions"],
        "warnings": metadata["warnings"],
    }


def _comparison_metadata(
    options: argparse.Namespace,
    inputs: CohortInputs,
    comparison: Comparison,
    paths: ComparisonOutputs,
    labels: ComparisonLabels,
    individual_metadata: tuple[dict, dict],
) -> dict:
    """Summarise the comparison, including the provenance of both cohorts.

    :param options: Source paths and requested observation window.
    :param inputs: Validated run and applicable model and analysis settings.
    :param comparison: Aligned individual and shared numerical results.
    :param paths: Destinations for the comparison and both individual cohorts.
    :param labels: User-facing cohort identities.
    :param individual_metadata: Metadata from the existing single-cohort exporter.
    :return: JSON-ready comparison summary and companion file references.
    :raises ValueError: Attributed and observed distance changes disagree.
    """
    metadata_a, metadata_b = individual_metadata
    samples, intervals = comparison.samples, comparison.intervals
    config = inputs.recording.config
    whole_window = summarise_period(samples, intervals)
    distance_observations = [(row.time_s, row.separation_bl) for row in samples]
    minimum = distance_extreme(distance_observations, maximum=False)
    maximum = distance_extreme(distance_observations, maximum=True)
    issues = Counter(
        issue
        for issue in chain(
            (row.spatial_issue for row in samples),
            (row.issue for row in intervals),
        )
        if issue is not None
    )
    warnings = [f"{issue} ({count})" for issue, count in issues.items()]
    if not intervals:
        warnings.append(
            "Only one recorded sample; interval measurements are unavailable."
        )

    return {
        "schema_version": 1,
        **source_metadata(options, inputs),
        "cohort_a": _cohort_reference(labels.a, paths.cohort_a, metadata_a),
        "cohort_b": _cohort_reference(labels.b, paths.cohort_b, metadata_b),
        "fish_id_convention": metadata_a["fish_id_convention"],
        "coverage": metadata_a["interval"],
        "units": {
            "time": "s",
            "positions": "BL",
            "distance": "BL",
            "velocity_and_rates": "BL/s",
            "angles": "degrees",
            "weighting_vector": "dimensionless",
            "signed_shares": "percent",
        },
        "coordinates": {
            "boundary": config.boundary.value,
            "arena_size_bl": [config.width, config.height],
            "enclosed": "Recorded Cartesian coordinates.",
            "periodic": (
                "Both cohorts occupy one local image, anchored to the lowest fish ID "
                "in A before temporal linking. Combined span must be less than half "
                "each arena dimension, allowing for position tolerance. A single "
                "shift must uniquely link all fish within the configured travel bound. "
                "On a failed link the affected interval is unavailable and a valid "
                "local sample starts a new, independently anchored segment."
            ),
            "relative_vector": "Centroid B minus centroid A in the shared image.",
            "spatially_unwrapped_samples": sum(
                row.spatially_unwrapped is True for row in samples
            ),
            "valid_samples": sum(row.separation_bl is not None for row in samples),
            "trajectory_segments": max(
                (row.trajectory_segment or 0 for row in samples)
            ),
        },
        "model_parameters": {
            **metadata_a["model_parameters"],
            "encounter_threshold_bl": inputs.encounter_distance,
            "group_distance_bl": inputs.group_distance,
            "group_distance_source": (
                "workbook"
                if inputs.context is not None
                else "analysis preset"
                if options.analysis_preset is not None
                else "default"
            ),
        },
        "tolerances": {
            "distance_bl": POSITION_TOLERANCE_BL,
            "sample_time_s": TIME_TOLERANCE,
            "stationary_speed_bl_per_s": SPEED_TOLERANCE_BL_PER_S,
            "direction_vector_magnitude": DIRECTION_TOLERANCE,
            "rate_reconciliation_bl_per_s": RATE_RECONCILIATION_BL_PER_S,
            "distance_reconciliation_bl": DISTANCE_RECONCILIATION_BL,
            "percent_denominator_bl": DISTANCE_RECONCILIATION_BL,
            "reconciliation_relative": RECONCILIATION_RELATIVE_TOLERANCE,
        },
        "conventions": {
            "interval_timestamp": "Midpoint of successive recorded samples.",
            "contributions": (
                "Exact signed changes in sampled separation in the arena reference "
                "frame. Positive contributes to divergence; negative to convergence."
            ),
            "angles": "Smaller angle to the reference toward the other centroid.",
            "guarantee": (
                "For every source fish, at least one target fish is within the outer "
                "attraction radius at the sample if the directional upper bound is "
                "strictly below the threshold after tolerance. This is a radial "
                "guarantee only. Inconclusive bounds cannot establish neighbour range."
            ),
            "unavailable": "Empty CSV cells or JSON null. See status and issue fields.",
            "subtotals": "Sum of available intervals. Totals require full coverage.",
        },
        "separation": {
            "initial_bl": whole_window.start_separation_bl,
            "final_bl": whole_window.end_separation_bl,
            "minimum": asdict(minimum) if minimum is not None else None,
            "maximum": asdict(maximum) if maximum is not None else None,
        },
        "whole_window": asdict(whole_window),
        "warnings": warnings,
        "outputs": {
            "samples": paths.samples.name,
            "intervals": paths.intervals.name,
            "cumulative": paths.cumulative.name,
            "charts": {name: path.name for name, path in paths.charts.items()},
        },
    }


def analyse_cohort_comparison(options: argparse.Namespace) -> None:
    """Resolve two fixed memberships and export their common-window comparison.

    :param options: Validated comparison arguments.
    :raises ValueError: The selections, sources or period coverage are invalid.
    :raises OSError: A source or destination could not be accessed.
    """
    inputs = load_cohort_inputs(options)
    selection_a = resolve_members(inputs, selection_options(options))
    selection_b = resolve_members(inputs, selection_options(options, "_b"))
    labels = ComparisonLabels(
        options.label_a or "Cohort A", options.label_b or "Cohort B"
    )
    comparison = compare_cohorts(
        inputs.recording,
        inputs.snapshots,
        selection_a.members,
        selection_b.members,
        inputs.encounter_distance,
        inputs.context,
    )
    samples, intervals = comparison.samples, comparison.intervals
    cumulative = cumulative_contributions(samples, intervals)
    paths = _output_paths(options.output, options.cohort_chart_format)
    payloads_a, metadata_a = cohort_payloads(
        options, inputs, selection_a, comparison.cohort_a, paths.cohort_a, "none"
    )
    payloads_b, metadata_b = cohort_payloads(
        options, inputs, selection_b, comparison.cohort_b, paths.cohort_b, "none"
    )
    config = inputs.recording.config
    charts = (
        render_comparison_charts(
            comparison, cumulative, labels, config.field_of_view / 2
        )
        if paths.charts
        else {}
    )
    metadata = _comparison_metadata(
        options, inputs, comparison, paths, labels, (metadata_a, metadata_b)
    )
    payloads = {
        paths.samples: rows_csv(ComparisonSample, samples),
        paths.intervals: rows_csv(ComparisonInterval, intervals),
        paths.cumulative: rows_csv(CumulativeContribution, cumulative),
        **payloads_a,
        **payloads_b,
        **{paths.charts[name]: contents for name, contents in charts.items()},
        paths.metadata: (
            json.dumps(metadata, indent=2, allow_nan=False) + "\n"
        ).encode(),
    }
    for path, contents in payloads.items():
        write_atomically(path, [contents])

    print(
        f"Saved {len(samples):,} samples and {len(intervals):,} intervals "
        f"for cohorts of {len(selection_a.members):,} and "
        f"{len(selection_b.members):,} fish "
        f"to {paths.samples} and {paths.intervals}."
    )
    print(f"Saved comparison summary and output references to {paths.metadata}.")
    for warning in metadata["warnings"]:
        _LOGGER.warning("%s", warning)
