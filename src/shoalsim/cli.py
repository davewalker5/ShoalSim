"""Run simulations and analyse recordings or experiments from the command line."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from itertools import combinations
from pathlib import Path

from shoalsim.analyse_cli import analyse_recording, list_charts
from shoalsim.analysis.chart_options import CHART_OPTIONS
from shoalsim.cohort_cli import (
    analyse_cohort,
    validate_cohort_arguments,
)
from shoalsim.cohort_comparison_cli import analyse_cohort_comparison, comparison_outputs
from shoalsim.cohort_export import cohort_outputs
from shoalsim.experiment_cli import analyse_experiment, validate_experiment_arguments
from shoalsim.simulate_cli import parse_duration, simulate


def _parser() -> argparse.ArgumentParser:
    """
    Build the command-line argument parser.

    :return: Parser for the simulation and analysis stages.
    """
    parser = argparse.ArgumentParser(
        prog="shoalsim-cli", description=__doc__, allow_abbrev=False
    )
    parser.add_argument(
        "-s",
        "--simulate",
        action="store_true",
        help="Run a simulation",
    )
    parser.add_argument(
        "-a",
        "--analyse",
        action="store_true",
        help="Analyse a recording or experiment",
    )
    parser.add_argument(
        "-e",
        "--experiment",
        action="store_true",
        help="Work with an experiment",
    )
    parser.add_argument(
        "-va",
        "--validate",
        action="store_true",
        help="Validate experiment inputs",
    )
    parser.add_argument(
        "-i",
        "--interpretation",
        action="store_true",
        help="Interpret existing experiment analysis results",
    )
    parser.add_argument(
        "--pdf",
        action="store_true",
        help="Generate a PDF alongside the experiment HTML report",
    )
    parser.add_argument(
        "-rf",
        "--report-folder",
        type=Path,
        help="Directory containing experiment analysis and interpretation outputs",
    )
    parser.add_argument(
        "-at",
        "--aggregation-threshold",
        type=float,
        help="Grouped fish fraction required for aggregation",
    )
    parser.add_argument(
        "-dgt",
        "--dominant-group-threshold",
        type=float,
        help="Population fraction required in the largest group",
    )
    parser.add_argument(
        "-ot",
        "--order-threshold",
        type=float,
        help="Establishment threshold for group-weighted order",
    )
    parser.add_argument(
        "-olt",
        "--order-loss-threshold",
        type=float,
        help="Loss threshold for group-weighted order",
    )
    parser.add_argument(
        "-mp",
        "--milestone-persistence",
        type=float,
        help="Milestone persistence threshold",
    )
    parser.add_argument(
        "-ef",
        "--experiment-folder",
        type=Path,
        help="Experiment directory containing numbered runs",
    )
    parser.add_argument(
        "-th",
        "--threshold",
        type=float,
        help="Exclusive post-settling threshold in seconds",
    )
    parser.add_argument(
        "-sp",
        "--simulation-preset",
        type=Path,
        help="Path to the simulation preset",
    )
    parser.add_argument(
        "-du",
        "--duration",
        type=parse_duration,
        help="Simulation duration in seconds",
    )
    parser.add_argument(
        "-rr",
        "--run-recording",
        type=Path,
        help="Path to the run recording",
    )
    parser.add_argument(
        "-ap",
        "--analysis-preset",
        type=Path,
        help="Path to the analysis preset",
    )
    parser.add_argument(
        "-as",
        "--analysis-spreadsheet",
        "--spreadsheet",
        help="Run workbook output, cohort workbook input or experiment workbook name",
    )
    parser.add_argument(
        "-dc",
        "--density-chart",
        type=Path,
        help="Path to the generated density chart",
    )
    parser.add_argument(
        "-ch",
        "--chart-png",
        action="append",
        nargs=2,
        default=[],
        metavar=("CHART", "FILE"),
        help="Chart type and PNG file name for chart export",
    )
    parser.add_argument(
        "-lc",
        "--list-charts",
        action="store_true",
        help="List the chart groups and names for --chart-png",
    )
    parser.add_argument(
        "-co",
        "--cohort",
        action="store_true",
        help="Measure a fixed set of fish with --analyse",
    )
    parser.add_argument(
        "-st",
        "--start",
        type=float,
        help="Start time in seconds"
    )
    parser.add_argument(
        "-en",
        "--end",
        type=float, help="End time in seconds"
    )
    parser.add_argument(
        "-fi",
        "--fish-ids",
        help="Comma-separated fish IDs"
    )
    parser.add_argument(
        "-ff",
        "--fish-file",
        type=Path,
        help="Text file containing fish IDs")
    parser.add_argument(
        "-gr",
        "--group",
        help="Persistent group ID from the input workbook"
    )
    parser.add_argument(
        "-sn",
        "--snapshot",
        type=float,
        help="Group snapshot time"
    )
    parser.add_argument(
        "-op",
        "--output",
        type=Path,
        help="Cohort CSV destination"
    )
    parser.add_argument(
        "-cf",
        "--cohort-chart-format",
        choices=("svg", "none"),
        help="File format for exported cohort analysis charts"
    )
    parser.add_argument(
        "-cc",
        "--compare-cohorts",
        action="store_true",
        help="Compare two cohorts with --analyse. Unsuffixed selection options set A",
    )
    parser.add_argument(
        "-fib",
        "--fish-ids-b",
        help="Comma-separated fish IDs for cohort B")
    parser.add_argument(
        "-ffb",
        "--fish-file-b",
        type=Path,
        help="Text file containing fish IDs for cohort B"
    )
    parser.add_argument(
        "-grb",
        "--group-b",
        help="Group ID for cohort B")
    parser.add_argument(
        "-snb",
        "--snapshot-b",
        type=float,
        help="Group snapshot time for cohort B"
    )
    parser.add_argument(
        "-la",
        "--label-a",
        help="Descriptive label for cohort A")
    parser.add_argument(
        "-lb",
        "--label-b",
        help="Descriptive label for cohort B")
    return parser


def _validate_arguments(
    parser: argparse.ArgumentParser, options: argparse.Namespace
) -> None:
    """
    Check required arguments and prevent outputs from replacing other arguments.

    :param parser: Parser used to report usage errors.
    :param options: Parsed stage and path arguments.
    """
    validate_cohort_arguments(parser, options)
    validate_experiment_arguments(parser, options)
    if options.experiment:
        return

    if options.analysis_spreadsheet is not None:
        options.analysis_spreadsheet = Path(options.analysis_spreadsheet)

    if not (options.simulate or options.analyse):
        parser.error("select --simulate, --analyse or both")

    if options.run_recording is None:
        parser.error("--run-recording is required")

    if options.cohort or options.compare_cohorts:
        inputs = tuple(
            path
            for path in (
                options.run_recording,
                options.analysis_preset,
                options.analysis_spreadsheet,
                options.fish_file,
                options.fish_file_b,
            )
            if path is not None
        )
        outputs = comparison_outputs if options.compare_cohorts else cohort_outputs
        _validate_paths(
            parser, inputs, outputs(options.output, options.cohort_chart_format)
        )
        return

    if options.simulate and (
        options.simulation_preset is None or options.duration is None
    ):
        parser.error("--simulate requires --simulation-preset and --duration")

    if options.analyse and (
        options.analysis_preset is None or options.analysis_spreadsheet is None
    ):
        parser.error("--analyse requires --analysis-preset and --analysis-spreadsheet")

    if options.density_chart is not None and not options.analyse:
        parser.error("--density-chart requires --analyse")

    if options.chart_png and not options.analyse:
        parser.error("--chart-png requires --analyse")

    inputs = []
    outputs = []
    if options.simulate:
        inputs.append(options.simulation_preset)
        outputs.append(options.run_recording)
    else:
        inputs.append(options.run_recording)

    if options.analyse:
        inputs.append(options.analysis_preset)
        outputs.append(options.analysis_spreadsheet)
        if options.analysis_spreadsheet.suffix.lower() != ".xlsx":
            parser.error("--analysis-spreadsheet must end in .xlsx")

    if options.density_chart is not None:
        outputs.append(options.density_chart)
        if options.density_chart.suffix.lower() != ".png":
            parser.error("--density-chart must end in .png")

    for name, filename in options.chart_png:
        if name not in CHART_OPTIONS:
            parser.error(
                f"unknown chart {name!r}. Use --list-charts to see chart names"
            )

        destination = Path(filename)
        if destination.suffix.lower() != ".png":
            parser.error("--chart-png destinations must end in .png")

        outputs.append(destination)

    _validate_paths(parser, inputs, outputs)


def _validate_paths(
    parser: argparse.ArgumentParser, inputs: Sequence[Path], outputs: Sequence[Path]
) -> None:
    """Prevent an output from replacing a source or another output.

    :param parser: Parser used to report conflicting paths.
    :param inputs: Source paths to protect.
    :param outputs: Destination paths that must be distinct.
    """
    pairs = list(combinations(outputs, 2))
    pairs.extend((output, source) for output in outputs for source in inputs)
    for first, second in pairs:
        if first.resolve() == second.resolve() or (
            first.exists() and second.exists() and first.samefile(second)
        ):
            parser.error(f"output paths must be distinct from other paths ({first})")


def main(arguments: Sequence[str] | None = None) -> int:
    """
    Run the requested stages in order and report errors to standard error.

    :param arguments: Arguments excluding the command name, or None for sys.argv.
    :return: Zero on success, one on a stage error or 130 when interrupted.
    """
    parser = _parser()
    options = parser.parse_args(arguments)
    if options.list_charts and not (
        options.experiment
        or options.interpretation
        or options.pdf
        or options.cohort
        or options.compare_cohorts
        or options.fish_ids_b is not None
        or options.fish_file_b is not None
        or options.group_b is not None
        or options.snapshot_b is not None
        or options.label_a is not None
        or options.label_b is not None
        or options.cohort_chart_format is not None
    ):
        list_charts()
        return 0

    try:
        _validate_arguments(parser, options)
        if options.compare_cohorts:
            analyse_cohort_comparison(options)
            return 0

        if options.cohort:
            analyse_cohort(options)
            return 0

        if options.experiment:
            analyse_experiment(options)
            return 0

        if options.simulate:
            simulate(
                options.simulation_preset,
                options.duration,
                options.run_recording,
            )

        if options.analyse:
            analyse_recording(options)

    except (OSError, ValueError, OverflowError) as error:
        print(f"shoalsim-cli: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("shoalsim-cli: interrupted", file=sys.stderr)
        return 130

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
