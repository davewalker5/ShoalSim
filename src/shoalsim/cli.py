"""Run simulations and analyse recordings without opening the desktop application."""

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
from shoalsim.model.simulation import Simulation
from shoalsim.model.spatial import SpatialGroupSettings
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
        "-S", "--simulate", action="store_true", help="run a simulation"
    )
    parser.add_argument(
        "-A", "--analyse", action="store_true", help="analyse a run recording"
    )
    parser.add_argument("-p", "--simulation-preset", type=Path, help="simulation JSON")
    parser.add_argument("-t", "--duration", type=_duration, help="simulation seconds")
    parser.add_argument("-r", "--run-recording", type=Path, help="run recording JSON")
    parser.add_argument("-a", "--analysis-preset", type=Path, help="analysis JSON")
    parser.add_argument(
        "-o", "--spreadsheet", type=Path, help="analysis workbook (.xlsx)"
    )
    parser.add_argument("-d", "--density-png", type=Path, help="density charts (.png)")
    parser.add_argument(
        "-c",
        "--chart-png",
        action="append",
        nargs=2,
        default=[],
        metavar=("CHART", "FILE"),
        help="Charts tab selection and PNG destination (repeatable)",
    )
    parser.add_argument(
        "-l",
        "--list-charts",
        action="store_true",
        help="list chart groups and names for --chart-png and exit",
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
    if not (options.simulate or options.analyse):
        parser.error("select --simulate, --analyse or both")

    if options.run_recording is None:
        parser.error("--run-recording is required")

    if options.simulate and (
        options.simulation_preset is None or options.duration is None
    ):
        parser.error("--simulate requires --simulation-preset and --duration")

    if options.analyse and (
        options.analysis_preset is None or options.spreadsheet is None
    ):
        parser.error("--analyse requires --analysis-preset and --spreadsheet")

    if options.density_png is not None and not options.analyse:
        parser.error("--density-png requires --analyse")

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
        outputs.append(options.spreadsheet)
        if options.spreadsheet.suffix.lower() != ".xlsx":
            parser.error("--spreadsheet must end in .xlsx")

    if options.density_png is not None:
        outputs.append(options.density_png)
        if options.density_png.suffix.lower() != ".png":
            parser.error("--density-png must end in .png")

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
    from shoalsim.ui.analysis.density_tab import DensityTab

    tab = DensityTab()
    tab.resize(1200, 600)
    tab.set_recording(recording)
    tab.set_settings(
        preset.grid_columns, preset.grid_rows, preset.start_sample, preset.end_sample
    )
    tab.ensurePolished()
    tab.layout().activate()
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
    export_analysis(result, options.spreadsheet, datasets, group_settings)
    print(f"Saved analysis workbook to {options.spreadsheet}.")

    if options.density_png is not None or options.chart_png:
        from PySide6.QtWidgets import QApplication

        from shoalsim.ui.analysis.analysis_chart import AnalysisChart

        application = QApplication.instance() or QApplication(
            ["shoalsim-cli", "-platform", "offscreen"]
        )
        application.processEvents()
        if options.density_png is not None:
            _export_density(recording, preset, options.density_png)

        if options.chart_png:
            chart = AnalysisChart()
            for name, filename in options.chart_png:
                chart.display(result, CHART_OPTIONS[name])
                _save_png(chart.capture_chart(), Path(filename))
                print(f"Saved {name} to {filename}.")


def main(arguments: Sequence[str] | None = None) -> int:
    """
    Run the requested stages in order and report errors to standard error.

    :param arguments: Arguments excluding the command name, or None for sys.argv.
    :return: Zero on success, one on a stage error or 130 when interrupted.
    """
    parser = _parser()
    options = parser.parse_args(arguments)
    if options.list_charts:
        group_header = "Chart group"
        group_width = max(map(len, (group_header, *CHART_GROUPS)))
        print(f"{group_header:<{group_width}}  Chart name")
        for group in sorted(CHART_GROUPS, key=str.casefold):
            for name in sorted(CHART_GROUPS[group], key=str.casefold):
                print(f"{group:<{group_width}}  {name}")

        return 0

    try:
        _validate_arguments(parser, options)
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
