"""Verify the behavioural space against controlled replay samples."""

from csv import reader
from dataclasses import replace
from pathlib import Path
from threading import Event
from unittest.mock import Mock

import numpy as np
import pytest
from openpyxl import load_workbook
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPalette
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QMessageBox,
    QTableView,
    QTableWidgetItem,
)

from shoalsim.analysis.measurement import DEFAULT_ENCOUNTER_DISTANCE
from shoalsim.analysis.run_analysis import analyse
from shoalsim.model.configuration import DEFAULTS, Boundary
from shoalsim.model.spatial import SpatialGroupSettings
from shoalsim.model.state import Snapshot
from shoalsim.persistence.analysis_export import ExportDataset, export_analysis
from shoalsim.persistence.recording import Recorder, RunRecording
from shoalsim.ui.analysis.analysis_window import AnalysisWindow
from shoalsim.ui.analysis.group_behaviour_tab import GroupBehaviourTab
from shoalsim.ui.shared.viewport import group_colour


def test_group_behaviour_follows_replay_and_connectivity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Plot aligned and rotating groups, then exercise missing readings and groups.

    :param tmp_path: Directory for the recording's analysis source path.
    :param monkeypatch: Fixture to intercept the invalid settings message.
    """
    application = QApplication.instance() or QApplication([])
    config = replace(DEFAULTS, population=7, boundary=Boundary.ENCLOSED)
    positions = np.array(
        [[5, 5], [15, 5], [16, 5], [30, 6], [29, 5], [30, 4], [31, 5]],
        dtype=float,
    )
    headings = np.array([0, 0, 0, np.pi, -np.pi / 2, 0, np.pi / 2])
    initial = Snapshot(positions, headings, 0)
    final = Snapshot(np.full_like(positions, 10), headings, 10)
    source = tmp_path / "groups.json"
    recorder = Recorder(config, 10, initial)
    recorder.capture(final)
    source.write_bytes(b"".join(recorder.json_chunks()))
    result = analyse(
        source,
        None,
        DEFAULT_ENCOUNTER_DISTANCE,
        Event(),
        Mock(),
        group_settings=SpatialGroupSettings(),
    )
    window = AnalysisWindow()
    try:
        window._display(result)
        tab = window._group_behaviour_tab
        assert window._tabs.tabText(window._tabs.indexOf(tab)) == "Group Behaviour"
        window.show()
        application.processEvents()
        timeline = window._timeline
        assert window._tabs.tabText(window._tabs.indexOf(timeline)) == "Event Timeline"
        window._tabs.setCurrentWidget(timeline)
        table = timeline.findChild(QTableView)
        model = table.model()
        headings = tuple(
            model.headerData(column, Qt.Orientation.Horizontal)
            for column in range(model.columnCount())
        )
        assert headings == ("Time (s)", "Step", "Event Type", "Event description")
        assert model.rowCount() == len(result.structural_events)
        assert model.index(0, 2).data() == "Group formation"
        window._replay.seek(1)
        window._open_settings()
        buttons = window._settings_dialog.findChild(QDialogButtonBox)
        accept = buttons.button(QDialogButtonBox.StandardButton.Ok)
        warning = Mock()
        monkeypatch.setattr(QMessageBox, "warning", warning)
        window._rotation_controls[1].setText("0.9")
        accept.click()
        warning.assert_called_once()
        assert window._settings_dialog.isVisible()
        assert window._analysis is result
        window._rotation_controls[1].setText("0.5")
        window._rotation_controls[2].setText("0")
        accept.click()
        assert not window._settings_dialog.isVisible()
        assert window._job is None
        assert window._analysis.structural_events is result.structural_events
        assert window._analysis.group_history is result.group_history
        assert window._analysis.rotation_samples is result.rotation_samples
        metadata = {
            window._metadata.item(row, 0).text(): window._metadata.item(row, 1).text()
            for row in range(window._metadata.rowCount())
        }
        assert metadata["Rotational order establishment persistence (s)"] == "0.0"
        assert window._replay.index == 1
        assert model.rowCount() == len(result.structural_events) + 1
        rows = [
            tuple(
                model.index(row, column).data() for column in range(model.columnCount())
            )
            for row in range(model.rowCount())
        ]
        (onset,) = [
            row
            for row, cells in enumerate(rows)
            if cells[2] == "Rotational Order Established"
        ]
        assert rows[onset][:2] == ("0", "0")
        assert rows[onset][3].startswith("G2 · Confirmed at 0 s")
        destination = tmp_path / "event-timeline.xlsx"
        export_analysis(window._analysis, destination, ExportDataset.EVENT_TIMELINE)
        workbook = load_workbook(destination, read_only=True)
        try:
            exported_headings, *exported_rows = workbook["Event Timeline"].values
            assert exported_headings == headings
            assert exported_rows == [
                (float(time), int(step), kind, description)
                for time, step, kind, description in rows
            ]
        finally:
            workbook.close()

        table.activated.emit(model.index(onset, 2))
        assert window._replay.index == 0
        window._tabs.setCurrentWidget(tab)
        assert not tab.grab().isNull()

        plot = tab._plot
        assert [group.component_id for group, _ in plot.groups] == [1, 2]
        assert [tab._geometry.item(0, col).text() for col in range(5)] == [
            "G1",
            "15.5",
            "5",
            "1",
            "0",
        ]
        assert tab._geometry.item(0, 6).text() == "Unavailable"
        assert tab._geometry.item(0, 11).text() == "G2"
        assert np.allclose(plot.groups[0][1], (1, 0))
        assert np.allclose(plot.groups[1][1], (0, 1))
        assert np.allclose(plot.population, result.values[0, :2])

        painter = Mock()
        plot._draw_markers(painter, QRectF(0, 0, 120, 80))
        rotating, aligned = [call.args for call in painter.drawEllipse.call_args_list]
        assert np.allclose((rotating[0].x(), rotating[0].y()), (0, 0))
        assert np.allclose((aligned[0].x(), aligned[0].y()), (120, 80))
        assert np.isclose(rotating[1] ** 2 / aligned[1] ** 2, 4 / 2)
        assert [call.args[0] for call in painter.setBrush.call_args_list[:2]] == [
            group_colour(1),
            group_colour(0),
        ]
        painter.drawPolygon.assert_called_once()

        window._replay.seek(1)
        assert not plot.groups
        assert plot.population is None
        assert "Groups with undefined readings: 1" in tab._availability.text()
        assert tab._geometry.rowCount() == 1
        assert [tab._geometry.item(0, col).text() for col in range(5)] == [
            "G2",
            "10",
            "10",
            "0",
            "0",
        ]

        window._replay.seek(0)
        window._display(
            analyse(
                result.source,
                result.recording,
                DEFAULT_ENCOUNTER_DISTANCE,
                Event(),
                Mock(),
                group_settings=SpatialGroupSettings(0.25),
            )
        )
        assert tab._geometry.rowCount() == 0
        assert not plot.groups
        assert plot.population is not None
        assert "No groups in this sample" in tab._availability.text()
    finally:
        window.close()


def test_group_chart_export_captures_sample_and_restores_focus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Save the scatter plot at click time and restore Analysis focus on cancel.

    :param tmp_path: Directory for the recording source path and PNG.
    :param monkeypatch: Fixture to intercept the save picker and window activation.
    """
    application = QApplication.instance() or QApplication([])
    config = replace(DEFAULTS, population=2, boundary=Boundary.ENCLOSED)
    headings = np.zeros(2)
    initial = Snapshot(np.array([[5, 5], [6, 5]]), headings, 0)
    final = Snapshot(np.array([[5, 5], [15, 5]]), headings, 10)
    recording = RunRecording(config, 10, (initial, final), False)
    result = analyse(
        tmp_path / "groups.json", recording, DEFAULT_ENCOUNTER_DISTANCE, Event(), Mock()
    )
    open_dialog = Mock()
    monkeypatch.setattr(QFileDialog, "open", open_dialog)
    window = AnalysisWindow()
    try:
        window._display(result)
        window.show()
        export = window._group_chart_export_button
        assert not export.isVisible()
        tab = window._group_behaviour_tab
        window._tabs.setCurrentWidget(tab)
        application.processEvents()
        assert export.isVisible()
        assert export.x() > window._replay_controls._speed.geometry().right()

        raise_window = Mock()
        activate_window = Mock()
        monkeypatch.setattr(window, "raise_", raise_window)
        monkeypatch.setattr(window, "activateWindow", activate_window)
        destination = tmp_path / "groups-group-behaviour-step-0.png"
        dialogs = set(window.findChildren(QFileDialog))
        export.click()
        (cancelled,) = set(window.findChildren(QFileDialog)) - dialogs
        assert cancelled.selectedFiles() == [str(destination)]
        cancelled.reject()
        application.processEvents()
        assert not destination.exists()
        assert not destination.with_suffix(".csv").exists()
        raise_window.assert_called_once_with()
        activate_window.assert_called_once_with()

        palette = tab.palette()
        palette.setColor(QPalette.ColorRole.Window, QColor("#303030"))
        palette.setColor(QPalette.ColorRole.Base, QColor("#202020"))
        palette.setColor(QPalette.ColorRole.Text, QColor("white"))
        tab.setPalette(palette)
        expected = tab.capture_chart().toImage()
        expected_details = tab.group_details()
        assert len(expected_details) == 2
        assert tab._plot.grab().toImage().pixelColor(0, 0) == QColor("#202020")
        assert expected.pixelColor(0, 0) == QColor("white")
        assert tab.palette().base().color() == QColor("#202020")
        dialogs = set(window.findChildren(QFileDialog))
        export.click()
        (accepted,) = set(window.findChildren(QFileDialog)) - dialogs
        window._replay.seek(1)
        assert tab.capture_chart().toImage() != expected
        assert len(tab.group_details()) == 1
        accepted.fileSelected.emit(str(destination))
        accepted.done(QDialog.DialogCode.Accepted)

        exported = QImage(str(destination), "PNG")
        assert not exported.isNull()
        assert (exported.width(), exported.height()) == (1200, 600)
        with destination.with_suffix(".csv").open(
            encoding="utf-8", newline=""
        ) as csv_file:
            assert list(map(tuple, reader(csv_file))) == list(expected_details)

        assert exported.convertToFormat(expected.format()) == expected
        window._tabs.setCurrentWidget(window._replay_tab)
        assert not export.isVisible()
        assert window._view_export_button.isVisible()
    finally:
        window.close()


def test_group_details_include_rows_below_scroll_area() -> None:
    """Capture every CSV row independently of the table's scroll position."""
    application = QApplication.instance() or QApplication([])
    tab = GroupBehaviourTab()
    tab.resize(640, 480)
    table = tab._geometry
    table.setRowCount(40)
    for row in range(table.rowCount()):
        for column in range(table.columnCount()):
            table.setItem(row, column, QTableWidgetItem(str(row + 1)))

    tab.show()
    try:
        application.processEvents()
        scroll = table.verticalScrollBar()
        horizontal = table.horizontalScrollBar()
        assert scroll.maximum() > 0
        assert horizontal.maximum() > 0
        assert scroll.value() == horizontal.value() == 0
        chart = tab.capture_chart().toImage()
        assert len(tab.group_details()) == 41
        assert tab.group_details()[-1][-1] == "40"

        table.item(table.rowCount() - 1, table.columnCount() - 1).setText("Last group")
        details = tab.group_details()
        assert details[-1][-1] == "Last group"
        assert tab.capture_chart().toImage() == chart
        assert scroll.value() == horizontal.value() == 0

        scroll.setValue(scroll.maximum())
        horizontal.setValue(horizontal.maximum())
        assert tab.group_details() == details
        assert scroll.value() == scroll.maximum()
        assert horizontal.value() == horizontal.maximum()
    finally:
        tab.close()
