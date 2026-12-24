"""Command-line selection and export for fixed-cohort analysis."""

import argparse
import csv
import io
import json
import logging
from math import isclose
from pathlib import Path
from re import fullmatch

from shoalsim.analysis.cohort import (
    CohortSample,
    group_members,
    interval_samples,
    measure_cohort,
)
from shoalsim.analysis.measurement import METRIC_VERSION
from shoalsim.analysis.run_analysis import METRICS
from shoalsim.model.configuration import MODEL_VERSION
from shoalsim.persistence.analysis_preset import AnalysisPreset
from shoalsim.persistence.cohort_workbook import load_group_context
from shoalsim.persistence.recording import RunRecording
from shoalsim.persistence.write_atomic import write_atomically
from shoalsim.version import application_version

_LOGGER = logging.getLogger(__name__)
_METRIC_FIELDS = tuple(metric.field for metric in METRICS)
_CENTRE_FIELDS = ("centroid_x_bl", "centroid_y_bl")


def validate_cohort_arguments(
    parser: argparse.ArgumentParser, options: argparse.Namespace
) -> None:
    """Check that cohort-specific options form a complete request.

    :param parser: Parser used to report usage errors.
    :param options: Parsed command-line options.
    """
    selections = (options.fish_ids, options.fish_file, options.group)
    if not options.cohort:
        if any(
            value is not None
            for value in (
                *selections,
                options.snapshot,
                options.start,
                options.end,
                options.output,
            )
        ):
            parser.error(
                "cohort selection, interval and output options require --cohort"
            )

        return

    if (
        not options.analyse
        or options.simulate
        or options.experiment
        or options.list_charts
    ):
        parser.error("--cohort requires --analyse as a standalone recording operation")

    if options.chart_png or any(
        value is not None
        for value in (
            options.density_chart,
            options.simulation_preset,
            options.duration,
        )
    ):
        parser.error("--cohort does not accept chart or simulation options")

    if sum(value is not None for value in selections) != 1:
        parser.error(
            "--cohort requires exactly one of --fish-ids, --fish-file or --group"
        )

    if options.group is not None and (
        options.snapshot is None or options.analysis_spreadsheet is None
    ):
        parser.error("--group requires --snapshot and an input --analysis-spreadsheet")

    if options.group is None and options.snapshot is not None:
        parser.error("--snapshot requires --group")

    if options.start is None or options.end is None or options.output is None:
        parser.error("--cohort requires --start, --end and --output")

    if options.output.suffix.lower() != ".csv":
        parser.error("--output must end in .csv for cohort analysis")


def cohort_outputs(output: Path) -> tuple[Path, Path, Path]:
    """Determine the CSV, metadata and reusable fish-list destinations.

    :param output: Requested CSV destination.
    :return: Paths for the three cohort outputs.
    """
    return output, output.with_suffix(".json"), output.with_suffix(".fish.txt")


def _explicit_members(tokens: list[str], population: int) -> tuple[int, ...]:
    """Validate, de-duplicate and sort explicit recording-order fish indices.

    :param tokens: IDs supplied on the command line or in a file.
    :param population: Number of fish in the source recording.
    :return: Canonically ordered fish IDs.
    :raises ValueError: An ID is invalid or unknown, or the selection is empty.
    """
    if not tokens or (len(tokens) == 1 and not tokens[0].strip()):
        raise ValueError("Cohort fish selection is empty.")

    members = set()
    duplicates = set()
    for token in tokens:
        value = token.strip()
        if fullmatch(r"[0-9]+", value) is None:
            raise ValueError(f"Invalid fish ID {token!r}. Use zero-based integers.")

        fish = int(value)
        if fish >= population:
            raise ValueError(
                f"Unknown fish ID {fish}. Valid IDs are 0–{population - 1}."
            )

        if fish in members:
            duplicates.add(fish)

        members.add(fish)

    if duplicates:
        _LOGGER.warning(
            "Duplicate fish IDs removed: %s", ", ".join(map(str, sorted(duplicates)))
        )

    return tuple(sorted(members))


def _csv_data(samples: list[CohortSample], size: int) -> bytes:
    """Encode metrics, unavailable fields and group counts in sample order.

    :param samples: Completed cohort measurements.
    :param size: Fixed number of selected fish.
    :return: UTF-8 CSV data.
    """
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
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
        )
    )
    for sample in samples:
        values = tuple(getattr(sample.metrics, field) for field in _METRIC_FIELDS)
        measurements = (*values, *sample.centre)
        unavailable = ", ".join(
            field
            for field, value in zip(
                (*_METRIC_FIELDS, *_CENTRE_FIELDS), measurements, strict=True
            )
            if value is None
        )
        writer.writerow(
            (
                sample.time,
                sample.metrics.step,
                size,
                *measurements,
                "unavailable" if sample.groups is None else "available",
                ""
                if sample.groups is None
                else json.dumps(sample.groups, sort_keys=True),
                unavailable,
            )
        )

    return stream.getvalue().encode("utf-8")


def analyse_cohort(options: argparse.Namespace) -> None:
    """Resolve a fixed cohort, measure its recorded state and publish the results.

    :param options: Validated cohort command-line options.
    :raises ValueError: Inputs are invalid or workbook and preset settings conflict.
    :raises OSError: An input or output could not be accessed.
    """
    recording = RunRecording.load(options.run_recording)
    snapshots = interval_samples(recording, options.start, options.end)
    context = (
        load_group_context(options.analysis_spreadsheet, recording)
        if options.analysis_spreadsheet is not None
        else None
    )
    preset = (
        AnalysisPreset.load(options.analysis_preset, last_sample=len(recording.samples))
        if options.analysis_preset is not None
        else AnalysisPreset()
    )
    encounter = preset.encounter_distance
    if context is not None:
        if options.analysis_preset is not None and (
            not isclose(encounter, context.encounter_distance, abs_tol=1e-12)
            or not isclose(preset.group_distance, context.group_distance, abs_tol=1e-12)
        ):
            raise ValueError(
                "Analysis preset distances do not match the workbook settings."
            )

        if options.analysis_preset is None:
            encounter = context.encounter_distance

    selection: dict[str, str | float] = {}
    if options.group is not None:
        assert context is not None
        members, actual = group_members(
            recording, context, options.group, options.snapshot
        )
        selection.update(
            method="group",
            group=options.group,
            at_s=options.snapshot,
            recorded_at_s=actual,
        )
    elif options.fish_file is not None:
        lines = options.fish_file.read_text(encoding="utf-8").splitlines()
        members = _explicit_members(
            [line for line in lines if line.strip()], recording.config.population
        )
        selection.update(method="fish_file", path=str(options.fish_file.resolve()))
    else:
        members = _explicit_members(
            options.fish_ids.split(","), recording.config.population
        )
        selection.update(method="fish_ids", requested_ids=options.fish_ids)

    readings = measure_cohort(recording, snapshots, members, encounter, context)
    config = recording.config
    output, metadata_path, fish_path = cohort_outputs(options.output)
    metadata = {
        "schema_version": 1,
        "shoalsim_version": application_version(),
        "model_version": MODEL_VERSION,
        "metrics_version": METRIC_VERSION,
        "recording": {
            "path": str(options.run_recording.resolve()),
            "sha256": recording.source_checksum,
            "schema_version": recording.schema_version,
            "seed": config.seed,
            "population": config.population,
            "time_step_s": config.time_step,
            "sample_interval_steps": recording.interval,
            "interrupted": recording.interrupted,
        },
        "analysis_preset": (
            str(options.analysis_preset.resolve()) if options.analysis_preset else None
        ),
        "group_workbook": (
            {
                "path": str(options.analysis_spreadsheet.resolve()),
                "schema_version": context.schema_version,
                "group_distance_bl": context.group_distance,
            }
            if context is not None
            else None
        ),
        "selection": selection,
        "fish_ids": members,
        "fish_id_convention": "Zero-based recording order",
        "fish_file": fish_path.name,
        "interval": {
            "requested_start_s": options.start,
            "requested_end_s": options.end,
            "first_sample_s": readings[0].time,
            "last_sample_s": readings[-1].time,
            "sample_count": len(readings),
        },
        "metrics": {
            "units": {
                **{metric.field: metric.unit for metric in METRICS},
                "time_s": "s",
                **dict.fromkeys(_CENTRE_FIELDS, "BL"),
            },
            "boundary": config.boundary.value,
            "arena_size_bl": [config.width, config.height],
            "encounter_threshold_bl": encounter,
            "encounter_comparison": "strictly below threshold",
            "rotation_centre": "Cohort least-squares centre",
            "mean_speed_source": "recorded speeds"
            if config.escape_speed_enabled
            else "configured speed",
            "unavailable": "Empty metric cells listed in unavailable_fields",
        },
    }
    write_atomically(
        metadata_path,
        [(json.dumps(metadata, indent=2, allow_nan=False) + "\n").encode()],
    )
    write_atomically(fish_path, ["".join(f"{fish}\n" for fish in members).encode()])
    write_atomically(output, [_csv_data(readings, len(members))])
    print(f"Saved {len(readings):,} samples for {len(members):,} fish to {output}.")
    print(f"Saved metadata to {metadata_path} and reusable IDs to {fish_path}.")
