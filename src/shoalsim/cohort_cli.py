"""Command-line selection and export for fixed-cohort analysis."""

import argparse
import json
import logging
from math import isclose
from re import fullmatch

from shoalsim.analysis.cohort import (
    group_members,
    interval_samples,
    measure_cohort,
)
from shoalsim.analysis.cohort_charts import render_cohort_charts
from shoalsim.analysis.cohort_movement import (
    CourseChange,
    MovementInterval,
    measure_movement,
)
from shoalsim.analysis.measurement import METRIC_VERSION
from shoalsim.cohort_export import (
    chart_outputs,
    cohort_csv,
    cohort_outputs,
    metadata_details,
    rows_csv,
)
from shoalsim.model.configuration import MODEL_VERSION
from shoalsim.persistence.analysis_preset import AnalysisPreset
from shoalsim.persistence.cohort_workbook import load_group_context
from shoalsim.persistence.recording import RunRecording
from shoalsim.persistence.write_atomic import write_atomically
from shoalsim.version import application_version

_LOGGER = logging.getLogger(__name__)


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
                options.cohort_chart_format,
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
    output, metadata_path, fish_path, movement_path, turning_path, *_ = cohort_outputs(
        options.output, options.cohort_chart_format
    )
    movement, turns = measure_movement(readings)
    charts = (
        {}
        if options.cohort_chart_format == "none"
        else render_cohort_charts(readings, movement, turns, config.turn_rate)
    )
    chart_paths = chart_outputs(output)
    details = metadata_details(readings, movement, turns, config)
    metadata = {
        "schema_version": 2,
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
        "cohort_size": len(members),
        "fish_id_convention": "Zero-based recording order",
        "fish_file": fish_path.name,
        "interval": {
            "requested_start_s": options.start,
            "requested_end_s": options.end,
            "first_sample_s": readings[0].time,
            "last_sample_s": readings[-1].time,
            "sample_count": len(readings),
        },
        "outputs": {
            "samples": output.name,
            "movement": movement_path.name,
            "turning": turning_path.name,
            "charts": {name: chart_paths[name].name for name in charts},
        },
        **details,
    }
    metadata["metrics"]["encounter_threshold_bl"] = encounter
    payloads = {
        output: cohort_csv(readings, len(members)),
        fish_path: "".join(f"{fish}\n" for fish in members).encode(),
        movement_path: rows_csv(MovementInterval, movement),
        turning_path: rows_csv(CourseChange, turns),
        **{chart_paths[name]: data for name, data in charts.items()},
        metadata_path: (
            json.dumps(metadata, indent=2, allow_nan=False) + "\n"
        ).encode(),
    }
    for path, data in payloads.items():
        write_atomically(path, [data])

    print(f"Saved {len(readings):,} samples for {len(members):,} fish to {output}.")
    print(f"Saved metadata to {metadata_path} and reusable IDs to {fish_path}.")
    print(f"Saved centroid motion to {movement_path} and turning to {turning_path}.")
    if charts:
        print(f"Saved {len(charts)} SVG charts beside {output.name}.")

    for warning in details["warnings"]:
        _LOGGER.warning("%s", warning)
