"""Run simulations and analyse recordings or experiments from the command line."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING

from shoalsim.analysis.chart_options import CHART_GROUPS, CHART_OPTIONS
from shoalsim.analysis.run_analysis import analyse
from shoalsim.experiment.comparison import compare_runs
from shoalsim.experiment.milestones import MilestoneSettings
from shoalsim.experiment.models import DEFAULT_THRESHOLD, DEFAULT_WORKBOOK
from shoalsim.experiment.output_paths import output_path
from shoalsim.experiment.report import export_report
from shoalsim.experiment.summary import load_experiment
from shoalsim.interpretation import export_interpretation
from shoalsim.model.simulation import Simulation
from shoalsim.model.spatial import SpatialGroupSettings
from shoalsim.pdf_report import export_pdf
from shoalsim.persistence.analysis_export import ExportDataset, export_analysis
from shoalsim.persistence.analysis_preset import AnalysisPreset
from shoalsim.persistence.preset import Preset
from shoalsim.persistence.recording import Recorder, RunRecording

if TYPE_CHECKING:
    from PySide6.QtGui import QImage, QPixmap


def _duration(value: str) -> Decimal:
    """
    Parse a positive simulation duration in seconds.

    :param value: Command-line argument.
    :return: Exact decimal duration.
    :raises argparse.ArgumentTypeError: The duration is invalid.
    """
    try:
        duration = Decimal(value)
    except InvalidOperation as error:
        raise argparse.ArgumentTypeError(
            "duration must be a positive number"
        ) from error

    if not duration.is_finite() or duration <= 0:
        raise argparse.ArgumentTypeError("duration must be finite and positive")

    return duration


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
        "-an",
        action="store_true",
        help="Generate an experiment analysis report",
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
        type=_duration,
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
        help="Analysis workbook output path or common experiment workbook filename",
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
    return parser


def _validate_arguments(
    parser: argparse.ArgumentParser, options: argparse.Namespace
) -> None:
    """
    Check required arguments and prevent outputs from replacing other arguments.

    :param parser: Parser used to report usage errors.
    :param options: Parsed stage and path arguments.
    """
    if options.pdf and not (
        options.experiment and (options.an or options.analyse or options.interpretation)
    ):
        parser.error(
            "--pdf requires experiment analysis (-e -an) or interpretation (-e -i)"
        )

    analysis_values = (
        options.aggregation_threshold,
        options.dominant_group_threshold,
        options.order_threshold,
        options.order_loss_threshold,
        options.milestone_persistence,
    )
    report_options = options.report_folder is not None or any(
        value is not None for value in analysis_values
    )
    if options.experiment:
        if (
            options.simulate
            or options.list_charts
            or options.chart_png
            or any(
                getattr(options, name) is not None
                for name in (
                    "simulation_preset",
                    "duration",
                    "run_recording",
                    "analysis_preset",
                    "density_chart",
                )
            )
        ):
            parser.error("--experiment cannot be combined with recording operations")

        options.analyse = options.analyse or options.an
        if options.experiment_folder is None or not (
            options.validate or options.analyse or options.interpretation
        ):
            parser.error("--experiment requires --experiment-folder and -va, -an or -i")

        if options.interpretation:
            if options.validate or options.analyse:
                parser.error(
                    "--interpretation cannot be combined with validation or analysis"
                )

            if any(
                value is not None
                for value in (
                    *analysis_values,
                    options.threshold,
                    options.analysis_spreadsheet,
                )
            ):
                parser.error(
                    "--interpretation uses source settings. Omit analysis options."
                )

            return

        if not options.analyse and report_options:
            parser.error("Report options require experiment analysis (-E -an).")

        return

    if (
        options.validate
        or options.an
        or options.interpretation
        or options.experiment_folder is not None
        or options.threshold is not None
        or report_options
    ):
        parser.error("experiment options require --experiment")

    if options.analysis_spreadsheet is not None:
        options.analysis_spreadsheet = Path(options.analysis_spreadsheet)

    if not (options.simulate or options.analyse):
        parser.error("select --simulate, --analyse or both")

    if options.run_recording is None:
        parser.error("--run-recording is required")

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

    pairs = list(combinations(outputs, 2))
    pairs.extend((output, source) for output in outputs for source in inputs)
    for first, second in pairs:
        if first.resolve() == second.resolve() or (
            first.exists() and second.exists() and first.samefile(second)
        ):
            parser.error(f"output paths must be distinct from other paths ({first})")


def _simulate(preset: Preset, duration: Decimal, destination: Path) -> None:
    """
    Advance the fixed-step simulation and publish its standard JSON recording.

    :param preset: Model settings and recording interval.
    :param duration: Requested simulated seconds.
    :param destination: Run recording to write.
    :raises ValueError: The duration is too short or recording capacity is exceeded.
    :raises OSError: The recording could not be written.
    """
    time_step = Fraction(str(preset.config.time_step))
    steps = Fraction(duration) // time_step
    if steps < 1:
        raise ValueError("Duration must cover at least one simulation step.")

    simulation = Simulation(preset.config)
    recorder = Recorder(preset.config, preset.recording.interval, simulation.snapshot)
    for _ in range(steps):
        recorder.capture(simulation.advance())
        if recorder.interrupted:
            raise ValueError(
                "Recording capacity exceeded. Use a larger recording interval."
            )

    recorder.save(destination)

    print(f"Saved {recorder.sample_count:,} samples to {destination}.")


def _export_density(
    recording: RunRecording, preset: AnalysisPreset, destination: Path
) -> None:
    """
    Render both density charts using the desktop renderer on an offscreen surface.

    :param recording: Recording supplying the fish positions.
    :param preset: Grid dimensions and validated sample interval.
    :param destination: PNG image to write.
    :raises OSError: The PNG could not be written.
    """
    from PySide6.QtCore import Qt

    from shoalsim.ui.analysis.density_tab import DensityTab

    tab = DensityTab()
    tab.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    tab.resize(1200, 600)
    tab.set_recording(recording)
    tab.set_settings(
        preset.grid_columns, preset.grid_rows, preset.start_sample, preset.end_sample
    )
    # Showing the tab lays out the two child charts before capture.
    tab.show()
    _save_png(tab.capture_charts(), destination)
    print(f"Saved density charts to {destination}.")


def _save_png(image: QImage | QPixmap, destination: Path) -> None:
    """
    Save a rendered chart as an atomic PNG output.

    :param image: Rendered chart.
    :param destination: PNG image to write.
    :raises OSError: The PNG could not be written.
    """
    from PySide6.QtCore import QIODevice, QSaveFile

    output = QSaveFile(str(destination))
    if not (
        output.open(QIODevice.OpenModeFlag.WriteOnly)
        and image.save(output, "PNG")
        and output.commit()
    ):
        raise OSError(f"Could not save {destination}: {output.errorString()}")


def _analyse(options: argparse.Namespace) -> None:
    """
    Analyse a standard recording and export all workbook datasets.

    :param options: Input preset and recording paths and export destinations.
    :raises ValueError: An analysis input or sample interval is invalid.
    :raises OSError: An input could not be read or an output could not be written.
    """
    recording = RunRecording.load(options.run_recording)
    count = len(recording.samples)
    preset = AnalysisPreset.load(options.analysis_preset, last_sample=count)
    if preset.end_sample > count:
        raise ValueError(f"Density sample endpoints must be within 1–{count}.")

    group_settings = SpatialGroupSettings(preset.group_distance)
    result = analyse(
        options.run_recording,
        recording,
        preset.encounter_distance,
        Event(),
        lambda _: None,
        group_settings=group_settings,
        rotation_settings=preset.rotational_order,
    )
    datasets = (
        ExportDataset.WHOLE_POPULATION
        | ExportDataset.GROUPS
        | ExportDataset.GROUP_AGGREGATES
        | ExportDataset.EVENT_TIMELINE
    )
    export_analysis(result, options.analysis_spreadsheet, datasets, group_settings)
    print(f"Saved analysis workbook to {options.analysis_spreadsheet}.")

    if options.density_chart is not None or options.chart_png:
        from PySide6.QtWidgets import QApplication

        from shoalsim.ui.analysis.analysis_chart import AnalysisChart

        application = QApplication.instance() or QApplication(
            ["shoalsim-cli", "-platform", "offscreen"]
        )
        application.processEvents()
        if options.density_chart is not None:
            _export_density(recording, preset, options.density_chart)

        if options.chart_png:
            chart = AnalysisChart()
            for name, filename in options.chart_png:
                chart.display(result, CHART_OPTIONS[name])
                _save_png(chart.capture_chart(), Path(filename))
                print(f"Saved {name} to {filename}.")


def _experiment(options: argparse.Namespace) -> None:
    """Dispatch interpretation or validate runs and export analysis.

    :param options: Validated experiment mode arguments.
    :raises ValueError: An input or report destination is invalid.
    :raises OSError: A directory or output file cannot be accessed.
    """
    report_folder = (
        options.report_folder or options.experiment_folder / "experiment-analysis"
    )
    if options.interpretation:
        output = export_interpretation(report_folder)
        print(f"Saved experiment interpretation to {output}.")
        if options.pdf:
            print(f"Saved experiment PDF to {export_pdf(output)}.")

        return

    threshold = DEFAULT_THRESHOLD if options.threshold is None else options.threshold
    workbook_name = (
        DEFAULT_WORKBOOK
        if options.analysis_spreadsheet is None
        else options.analysis_spreadsheet
    )
    experiment = load_experiment(
        options.experiment_folder,
        workbook_name=workbook_name,
        threshold=threshold,
        comparative=options.analyse,
    )
    print(f"Validated {len(experiment.runs)} run(s) in {options.experiment_folder}.")
    if len(experiment.runs) == 1:
        print("Cross-run comparison requires more than one run.")
    elif options.validate:
        print("Common settings:")
        for name, value in experiment.common_settings.items():
            print(f"  {name} = {value}")

    for name, values in experiment.differing_settings.items():
        details = ", ".join(
            f"{run.folder.name}={value}"
            for run, value in zip(experiment.runs, values, strict=True)
        )
        message = f"{name} differs across runs ({details})"
        if name == "simulation.seed":
            print(message)
        else:
            print(f"Warning: {message}", file=sys.stderr)

    for run in experiment.runs:
        for warning in run.warnings:
            print(f"Warning: {run.workbook}: {warning}", file=sys.stderr)

    if options.analyse:
        requested = {
            "aggregation": options.aggregation_threshold,
            "dominant_group": options.dominant_group_threshold,
            "establishment": options.order_threshold,
            "loss": options.order_loss_threshold,
            "persistence_s": options.milestone_persistence,
        }
        comparison = compare_runs(
            experiment,
            milestone_settings=MilestoneSettings(
                **{
                    name: value
                    for name, value in requested.items()
                    if value is not None
                }
            ),
        )
        report, results = export_report(
            comparison, options.experiment_folder, report_folder
        )
        print(f"Saved experiment report to {report}.")
        print(f"Saved structured results to {results}.")
        if options.pdf:
            output_path(report.with_suffix(".pdf"), experiment.runs)
            print(f"Saved experiment PDF to {export_pdf(report)}.")


def main(arguments: Sequence[str] | None = None) -> int:
    """
    Run the requested stages in order and report errors to standard error.

    :param arguments: Arguments excluding the command name, or None for sys.argv.
    :return: Zero on success, one on a stage error or 130 when interrupted.
    """
    parser = _parser()
    options = parser.parse_args(arguments)
    if options.list_charts and not (
        options.experiment or options.interpretation or options.pdf
    ):
        group_header = "Chart group"
        group_width = max(map(len, (group_header, *CHART_GROUPS)))
        print(f"{group_header:<{group_width}}  Chart name")
        for group in sorted(CHART_GROUPS, key=str.casefold):
            for name in sorted(CHART_GROUPS[group], key=str.casefold):
                print(f"{group:<{group_width}}  {name}")

        return 0

    try:
        _validate_arguments(parser, options)
        if options.experiment:
            _experiment(options)
            return 0

        if options.simulate:
            _simulate(
                Preset.load(options.simulation_preset),
                options.duration,
                options.run_recording,
            )

        if options.analyse:
            _analyse(options)

    except (OSError, ValueError, OverflowError) as error:
        print(f"shoalsim-cli: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("shoalsim-cli: interrupted", file=sys.stderr)
        return 130

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
