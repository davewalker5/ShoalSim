"""Command-line selection and export for fixed-cohort analysis."""

import argparse
import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from math import isclose
from pathlib import Path
from re import fullmatch

from shoalsim.analysis.cohort import (
    CohortSample,
    GroupContext,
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
from shoalsim.model.state import Snapshot
from shoalsim.persistence.analysis_preset import AnalysisPreset
from shoalsim.persistence.cohort_workbook import load_group_context
from shoalsim.persistence.recording import RunRecording
from shoalsim.persistence.write_atomic import write_atomically
from shoalsim.version import application_version

_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class SelectionOptions:
    """One fixed membership request from the command line."""

    fish_ids: str | None
    fish_file: Path | None
    group: str | None
    snapshot: float | None


@dataclass(frozen=True)
class CohortInputs:
    """Recording, common coverage and validated run analysis settings."""

    recording: RunRecording
    snapshots: tuple[Snapshot, ...]
    context: GroupContext | None
    encounter_distance: float
    group_distance: float


@dataclass(frozen=True)
class ResolvedSelection:
    """Fixed membership and the provenance of its selection."""

    members: tuple[int, ...]
    provenance: dict[str, str | float]


def selection_options(
    options: argparse.Namespace, suffix: str = ""
) -> SelectionOptions:
    """Read a single fixed-cohort selection from the parsed arguments.

    :param options: Parsed command-line options for both modes.
    :param suffix: Attribute suffix for the second comparison selection.
    :return: The four options involved in selecting fixed membership.
    """
    return SelectionOptions(
        *(
            getattr(options, name + suffix)
            for name in ("fish_ids", "fish_file", "group", "snapshot")
        )
    )


def _validate_selection(
    parser: argparse.ArgumentParser,
    selection: SelectionOptions,
    workbook: str | Path | None,
    suffix: str,
) -> None:
    """Check independently supplied fixed membership options.

    :param parser: Parser used to report usage errors.
    :param selection: The selection options for one cohort.
    :param workbook: Optional input workbook path.
    :param suffix: CLI suffix used to identify the selection in errors.
    """
    if (
        sum(
            value is not None
            for value in (selection.fish_ids, selection.fish_file, selection.group)
        )
        != 1
    ):
        parser.error(
            f"specify exactly one of --fish-ids{suffix}, "
            f"--fish-file{suffix} or --group{suffix}"
        )

    if selection.group is not None and (selection.snapshot is None or workbook is None):
        parser.error(
            f"--group{suffix} requires --snapshot{suffix} "
            "and an input --analysis-spreadsheet"
        )

    if selection.group is None and selection.snapshot is not None:
        parser.error(f"--snapshot{suffix} requires --group{suffix}")


def validate_cohort_arguments(
    parser: argparse.ArgumentParser, options: argparse.Namespace
) -> None:
    """Check that cohort-specific options form a complete request.

    :param parser: Parser used to report usage errors.
    :param options: Parsed command-line options.
    """
    first = selection_options(options)
    second = selection_options(options, "_b")
    if not options.compare_cohorts and any(
        value is not None
        for value in (
            second.fish_ids,
            second.fish_file,
            second.group,
            second.snapshot,
            options.label_a,
            options.label_b,
        )
    ):
        parser.error(
            "second-cohort options and labels require --compare-cohorts"
        )

    if not (options.cohort or options.compare_cohorts):
        if any(
            value is not None
            for value in (
                first.fish_ids,
                first.fish_file,
                first.group,
                first.snapshot,
                options.start,
                options.end,
                options.output,
                options.cohort_chart_format,
            )
        ):
            parser.error(
                "cohort selection, interval and output options require --cohort "
                "or --compare-cohorts"
            )

        return

    mode = "--compare-cohorts" if options.compare_cohorts else "--cohort"
    if options.cohort and options.compare_cohorts:
        parser.error("select either --cohort or --compare-cohorts")

    if (
        not options.analyse
        or options.simulate
        or options.experiment
        or options.list_charts
    ):
        parser.error(f"{mode} requires --analyse as a standalone recording operation")

    if options.chart_png or any(
        value is not None
        for value in (
            options.density_chart,
            options.simulation_preset,
            options.duration,
        )
    ):
        parser.error(f"{mode} does not accept chart or simulation options")

    _validate_selection(parser, first, options.analysis_spreadsheet, "")
    if options.compare_cohorts:
        _validate_selection(parser, second, options.analysis_spreadsheet, "-b")
        if any(
            label is not None and not label.strip()
            for label in (options.label_a, options.label_b)
        ):
            parser.error("cohort labels must contain text")

    if options.start is None or options.end is None or options.output is None:
        parser.error(f"{mode} requires --start, --end and --output")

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


def load_cohort_inputs(options: argparse.Namespace) -> CohortInputs:
    """Load the common recording and match any supplied workbook and preset.

    :param options: Validated cohort analysis or comparison arguments.
    :return: Source recording, actual samples and effective analysis settings.
    :raises ValueError: The input sources or requested coverage are invalid.
    :raises OSError: An input could not be read.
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

    return CohortInputs(
        recording,
        snapshots,
        context,
        encounter,
        context.group_distance if context is not None else preset.group_distance,
    )


def resolve_members(
    inputs: CohortInputs, options: SelectionOptions
) -> ResolvedSelection:
    """Resolve one cohort from a group snapshot or explicit recording-order IDs.

    :param inputs: Validated recording and optional group workbook data.
    :param options: Validated selection options for this cohort.
    :return: Fixed, canonically ordered IDs and the original selection parameters.
    :raises ValueError: The selected membership is invalid.
    :raises OSError: A fish ID file could not be read.
    """
    recording, context = inputs.recording, inputs.context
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

    return ResolvedSelection(members, selection)


def source_metadata(options: argparse.Namespace, inputs: CohortInputs) -> dict:
    """Describe the identity of the recording, workbook and preset.

    :param options: Validated paths and requested coverage.
    :param inputs: The sources and effective settings used in the analysis.
    :return: Provenance common to individual and comparison outputs.
    """
    recording, context = inputs.recording, inputs.context
    config = recording.config
    return {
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
    }


def cohort_payloads(
    options: argparse.Namespace,
    inputs: CohortInputs,
    selection: ResolvedSelection,
    readings: Sequence[CohortSample],
    output: Path,
    chart_format: str | None,
) -> tuple[dict[Path, bytes], dict]:
    """Prepare reproducible individual cohort outputs from existing measurements.

    :param options: Source paths and requested window.
    :param inputs: Loaded inputs and resolved settings.
    :param selection: Fixed IDs and their selection provenance.
    :param readings: Completed sample measurements on the recorded time axis.
    :param output: Main sample CSV destination.
    :param chart_format: SVG by default, or none for numerical data only.
    :return: Output payloads in write order and the individual metadata.
    """
    members = selection.members
    config = inputs.recording.config
    output, metadata_path, fish_path, movement_path, turning_path, *_ = cohort_outputs(
        output, chart_format
    )
    movement, turns = measure_movement(readings)
    charts = (
        {}
        if chart_format == "none"
        else render_cohort_charts(readings, movement, turns, config.turn_rate)
    )
    chart_paths = chart_outputs(output)
    details = metadata_details(readings, movement, turns, config)
    metadata = {
        "schema_version": 2,
        **source_metadata(options, inputs),
        "selection": selection.provenance,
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
    metadata["metrics"]["encounter_threshold_bl"] = inputs.encounter_distance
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
    return payloads, metadata


def analyse_cohort(options: argparse.Namespace) -> None:
    """Resolve a fixed cohort, measure its recorded state and publish the results.

    :param options: Validated cohort command-line options.
    :raises ValueError: Inputs are invalid or workbook and preset settings conflict.
    :raises OSError: An input or output could not be accessed.
    """
    inputs = load_cohort_inputs(options)
    selection = resolve_members(inputs, selection_options(options))
    readings = measure_cohort(
        inputs.recording,
        inputs.snapshots,
        selection.members,
        inputs.encounter_distance,
        inputs.context,
    )
    output = options.output
    payloads, metadata = cohort_payloads(
        options, inputs, selection, readings, output, options.cohort_chart_format
    )
    for path, data in payloads.items():
        write_atomically(path, [data])

    _, metadata_path, fish_path, movement_path, turning_path, *_ = cohort_outputs(
        output,
        options.cohort_chart_format,
    )
    members = selection.members
    charts = metadata["outputs"]["charts"]
    print(f"Saved {len(readings):,} samples for {len(members):,} fish to {output}.")
    print(f"Saved metadata to {metadata_path} and reusable IDs to {fish_path}.")
    print(f"Saved centroid motion to {movement_path} and turning to {turning_path}.")
    if charts:
        print(f"Saved {len(charts)} SVG charts beside {output.name}.")

    for warning in metadata["warnings"]:
        _LOGGER.warning("%s", warning)
