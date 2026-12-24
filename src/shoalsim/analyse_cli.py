"""Analyse recorded runs and export measurements and charts."""

from __future__ import annotations

import argparse
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING

from shoalsim.analysis.chart_options import CHART_GROUPS, CHART_OPTIONS
from shoalsim.analysis.run_analysis import analyse
from shoalsim.model.spatial import SpatialGroupSettings
from shoalsim.persistence.analysis_export import ExportDataset, export_analysis
from shoalsim.persistence.analysis_preset import AnalysisPreset
from shoalsim.persistence.recording import RunRecording

if TYPE_CHECKING:
    from PySide6.QtGui import QImage, QPixmap


def list_charts() -> None:
    """Print the available chart groups and names."""
    group_header = "Chart group"
    group_width = max(map(len, (group_header, *CHART_GROUPS)))
    print(f"{group_header:<{group_width}}  Chart name")
    for group in sorted(CHART_GROUPS, key=str.casefold):
        for name in sorted(CHART_GROUPS[group], key=str.casefold):
            print(f"{group:<{group_width}}  {name}")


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


def analyse_recording(options: argparse.Namespace) -> None:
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
