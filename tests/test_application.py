"""Exercise the Qt desktop workflow with isolated preferences."""

import json
import tomllib
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from openpyxl import load_workbook
from PySide6.QtCore import QPoint, QRectF, QSettings, Qt
from PySide6.QtGui import QColor, QImage, QKeySequence, QPalette, QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QGroupBox,
    QLabel,
    QMessageBox,
    QPushButton,
    QTabWidget,
    QToolBar,
    QToolButton,
)

from shoalsim.model.configuration import DEFAULTS, Boundary, Configuration
from shoalsim.model.spatial import (
    DEFAULT_GROUP_DISTANCE,
    SpatialGroupSettings,
    identify_groups,
)
from shoalsim.model.state import Snapshot
from shoalsim.persistence.analysis_export import ExportDataset
from shoalsim.persistence.preset import Preset, RecordingSettings
from shoalsim.persistence.recording import Recorder, RunRecording
from shoalsim.ui.analysis.analysis_window import AnalysisWindow
from shoalsim.ui.analysis.replay import PlaybackDirection
from shoalsim.ui.main import controller
from shoalsim.ui.main.application import MainWindow
from shoalsim.ui.shared.viewport import Viewport, group_colour, group_label


@pytest.fixture(scope="module")
def application() -> QApplication:
    """
    Create the Qt application for desktop tests.

    :return: Test-owned application instance.
    """
    return QApplication.instance() or QApplication([])


def test_desktop_workflow(
    application: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Use transport actions and file commands on a live Qt window.

    :param application: Shared Qt application.
    :param tmp_path: Isolated settings and configuration directory.
    :param monkeypatch: Fixture to substitute filenames for modal dialogs.
    """
    preferences = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    window = MainWindow(preferences)
    monkeypatch.setattr(
        QMessageBox, "question", lambda *_: QMessageBox.StandardButton.Discard
    )
    window.show()
    application.processEvents()
    try:
        project_file = Path(__file__).resolve().parents[1] / "pyproject.toml"
        with project_file.open("rb") as stream:
            project_version = tomllib.load(stream)["project"]["version"]

        assert any(
            label.text() == f"ShoalSim {project_version}"
            for label in window.findChildren(QLabel)
        )
        assert not window.windowIcon().pixmap(48, 48).isNull()
        assert window._main_splitter.widget(0).isAncestorOf(window.viewport)
        assert window._main_splitter.widget(1).isAncestorOf(window.editor)
        header = window._run_info.parentWidget()
        assert header.y() < window.viewport.y()
        header_icon = header.layout().itemAt(0).widget()
        gutter = window.viewport.x()
        assert gutter > 0
        assert header.x() + header_icon.x() == gutter
        monitor = window._monitor
        assert monitor.y() >= window.viewport.y() + window.viewport.height()
        assert monitor.x() == gutter
        assert monitor.width() == window.viewport.width()
        card = monitor._cards[0]
        original_palette = monitor.palette()
        for background, foreground in (("#ffffff", "#202020"), ("#202020", "#ffffff")):
            palette = QPalette(original_palette)
            palette.setColor(QPalette.ColorRole.Base, QColor(background))
            palette.setColor(QPalette.ColorRole.Text, QColor(foreground))
            monitor.setPalette(palette)
            image = card.grab().toImage()
            assert image.pixelColor(image.width() // 2, 2) == QColor(background)
            assert image.pixelColor(image.width() // 2, 0) != QColor(background)
            assert card.value.palette().color(card.value.foregroundRole()) == QColor(
                foreground
            )

        monitor.setPalette(original_palette)
        assert (
            monitor.parentWidget().height() - (monitor.y() + monitor.height()) == gutter
        )
        initial = window.controller.simulation.snapshot
        radius = window.editor._controls["repulsion_radius"]
        radius.setValue(6)
        assert "Zone radii" in window.statusBar().currentMessage()
        assert window.controller.simulation.snapshot is initial
        radius.setValue(window.controller.simulation.config.repulsion_radius)
        assert not window.statusBar().currentMessage()
        radius.setValue(2)
        assert window.controller.simulation.config.repulsion_radius == 2
        default_seed = window.editor.seed
        buttons = {button.text(): button for button in window.findChildren(QPushButton)}
        controls = [buttons[name] for name in ("Load", "Save", "Defaults")]
        assert controls[0].y() == controls[1].y() == controls[2].y()
        assert controls[0].x() < controls[1].x() < controls[2].x()
        assert window.menuWidget() is None
        seed_input = window.editor._controls["seed"]
        seed_button = seed_input.parentWidget().findChild(QToolButton)
        assert seed_button.accessibleName() == "New seed"
        assert not seed_button.icon().isNull()
        assert seed_button.x() > seed_input.x()
        seed_button.click()
        assert window.editor.seed != default_seed
        assert f"Seed {window.editor.seed} ·" in window._run_info.text()
        assert window.controller.simulation.config.seed == window.editor.seed

        path = tmp_path / "run.json"
        monkeypatch.setattr(
            QFileDialog, "getSaveFileName", lambda *_, **__: (str(path), "JSON")
        )
        buttons["Save"].click()
        active = window.controller.simulation.config
        assert Configuration.load(path) == active
        assert window._run_info.text().startswith("run · Model")
        loaded = replace(active, seed=default_seed + 1)
        path.write_text(loaded.to_json(), encoding="utf-8")
        buttons["Defaults"].click()
        assert window.controller.simulation.config == DEFAULTS
        window._step_action.trigger()
        assert window.controller.simulation.snapshot.step == 1
        monkeypatch.setattr(
            QFileDialog, "getOpenFileName", lambda *_, **__: (str(path), "JSON")
        )
        buttons["Load"].click()
        assert window.editor.configuration() == loaded
        assert window.controller.simulation.config == loaded
        assert window._run_info.text().startswith("run · Model")
        assert window.controller.simulation.snapshot.step == 0

        window._step_action.trigger()
        assert window.controller.simulation.snapshot.step == 1
        window._reset_action.trigger()
        assert window.controller.simulation.snapshot.step == 0
        assert f"Seed {window.editor.seed} ·" in window._run_info.text()
        assert not np.array_equal(
            window.controller.simulation.snapshot.positions, initial.positions
        )
        window._start_action.trigger()
        assert window.controller.running
        assert not window._step_action.isEnabled()
        assert not radius.isEnabled()
        assert not window._record_next.isEnabled()
        assert not window._sample_interval.isEnabled()
        assert not window._measurement_interval.isEnabled()
        assert not window._encounter_distance.isEnabled()
        assert window._save_recording_action.isEnabled()
        assert all(not button.isEnabled() for button in controls)
        assert not seed_button.isEnabled()
        QTest.qWait(1150)
        assert window.viewport.render_rate is not None
        window._pause_action.trigger()
        paused_step = window.controller.simulation.snapshot.step
        assert paused_step > 0
        assert window._step_action.isEnabled()
        assert radius.isEnabled()
        assert window._record_next.isEnabled()
        assert window._sample_interval.isEnabled()
        assert window._measurement_interval.isEnabled()
        assert window._encounter_distance.isEnabled()
        assert all(button.isEnabled() for button in controls)
        assert seed_button.isEnabled()
        QTest.qWait(100)
        assert window.controller.simulation.snapshot.step == paused_step
        window._step_action.trigger()
        assert window.controller.simulation.snapshot.step == paused_step + 1

        buttons["Defaults"].click()
        assert window.controller.simulation.snapshot.step == 0
        np.testing.assert_array_equal(
            window.controller.simulation.snapshot.positions, initial.positions
        )
        window._display_rate.setCurrentIndex(0)
        window._playback.setCurrentIndex(1)
        window.resize(900, 650)
        application.processEvents()
        assert not window.viewport.grab().isNull()
        domain, scale = window.viewport._domain_geometry()
        config = window.controller.simulation.config
        assert domain.width() / scale == pytest.approx(config.width)
        assert domain.height() / scale == pytest.approx(config.height)
    finally:
        window.close()

    assert preferences.value("display_rate") == "30 fps"
    assert preferences.value("playback") == "0.5×"


def test_active_preset_is_restored(
    application: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Restore the named preset across launches and clear its name after an edit.

    :param application: Shared Qt application.
    :param tmp_path: Directory for the test preferences and preset.
    :param monkeypatch: Fixture to provide the preset filename.
    """
    preferences = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    preset_path = tmp_path / "milling.example.json"
    config = replace(DEFAULTS, seed=DEFAULTS.seed + 1)
    preset_path.write_text(config.to_json(), encoding="utf-8")
    monkeypatch.setattr(
        QFileDialog, "getOpenFileName", lambda *_, **__: (str(preset_path), "JSON")
    )

    window = MainWindow(preferences)
    window._load_configuration()
    window.close()

    restored = MainWindow(preferences)
    save_dialog = Mock(return_value=("", ""))
    monkeypatch.setattr(QFileDialog, "getSaveFileName", save_dialog)
    try:
        assert restored.controller.simulation.config == config
        assert restored.editor.configuration() == config
        assert restored._run_info.text().startswith("milling.example · Model")
        restored._reset_action.trigger()
        assert restored._run_info.text().startswith("milling.example · Model")
        restored.editor.set_seed(DEFAULTS.seed)
        assert restored._run_info.text().startswith("Model")
        restored._save_settings()
        assert save_dialog.call_args.kwargs["options"] == (
            QFileDialog.Option.DontUseNativeDialog
        )
        assert save_dialog.call_args.args[2] == str(preset_path)
        assert Configuration.load(preset_path) == config

        restored._restore_defaults()
        restored._save_settings()
        assert save_dialog.call_args.args[2] == "shoalsim-settings.json"
    finally:
        restored.close()


def test_run_recording_workflow(
    application: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Exercise recording, export retry and preset compatibility.

    :param application: Shared Qt application.
    :param tmp_path: Isolated recording and preferences directory.
    :param monkeypatch: Substitute modal responses.
    """
    settings_file = tmp_path / "settings.ini"
    settings_format = QSettings.Format.IniFormat
    window = MainWindow(QSettings(str(settings_file), settings_format))
    save_dialog = Mock(return_value=("", ""))
    monkeypatch.setattr(QFileDialog, "getSaveFileName", save_dialog)
    warning = Mock()
    monkeypatch.setattr(QMessageBox, "warning", warning)
    confirm = Mock(return_value=QMessageBox.StandardButton.Cancel)
    monkeypatch.setattr(QMessageBox, "question", confirm)
    try:
        toolbar = next(
            bar
            for bar in window.findChildren(QToolBar)
            if bar.windowTitle() == "Transport"
        )
        actions = toolbar.actions()
        assert (
            actions[actions.index(window._pause_action) + 1]
            is window._save_recording_action
        )
        assert window._save_recording_action.text() == "Save"
        window._sample_interval.setValue(2)
        window._record_next.setChecked(True)
        window.controller.step()
        window.controller.set_playback(2)
        window.controller.pause()
        window.controller.step()
        window._sample_interval.setValue(1)
        window.controller.step()
        window.controller.step()
        window.controller.step()
        assert window.controller.recording.last_step == 4
        assert window.controller.recording.interval == 2
        assert window.controller.recording_interval == 1

        window._reset_action.trigger()
        assert window.controller.simulation.snapshot.step == 5
        confirm.assert_called_once()
        window.editor._controls["repulsion_radius"].setValue(6)
        assert window.controller.simulation.config == DEFAULTS

        bad_path = tmp_path / "missing" / "run.json"
        save_dialog.return_value = (str(bad_path), "JSON")
        window._save_recording_action.trigger()
        save_dialog.assert_called_with(
            window,
            "Save Run Recording",
            "shoalsim-recording.json",
            "JSON (*.json)",
            options=QFileDialog.Option.DontUseNativeDialog,
        )
        assert str(bad_path) in warning.call_args.args[2]
        assert window.controller.recording.unsaved

        export_path = tmp_path / "run.json"
        save_dialog.return_value = (str(export_path.with_suffix("")), "JSON")
        window._save_recording_action.trigger()
        run = RunRecording.load(export_path)
        assert run.config == DEFAULTS
        assert [sample.step for sample in run.samples] == [0, 2, 4]
        assert not window.controller.recording.unsaved
        window.controller.step()
        assert window.controller.recording.unsaved
        confirm.return_value = QMessageBox.StandardButton.Discard
        window._reset_action.trigger()
        assert window.controller.recording.sample_count == 1
        assert window.controller.recording.interval == 1

        assert window.editor.widget().isAncestorOf(window._sample_interval)
        assert window.editor.widget().isAncestorOf(window._record_next)
        assert not any(
            button.text() == "Set recordings folder…"
            for button in window.editor.widget().findChildren(QPushButton)
        )
        window._record_next.setChecked(False)
        preset_path = tmp_path / "preset.json"
        save_dialog.return_value = (str(preset_path), "JSON")
        window._save_settings()
        assert Preset.load(preset_path).recording == RecordingSettings(False, 1)
        data = json.loads(preset_path.read_text(encoding="utf-8"))
        assert "folder" not in data["recording"]
    finally:
        window.close()

    restored = MainWindow(QSettings(str(settings_file), settings_format))
    try:
        assert not restored._record_next.isChecked()
        assert restored._sample_interval.value() == 1
        legacy_path = tmp_path / "legacy.json"
        legacy_path.write_text(DEFAULTS.to_json(), encoding="utf-8")
        monkeypatch.setattr(
            QFileDialog, "getOpenFileName", lambda *_, **__: (str(legacy_path), "JSON")
        )
        restored._load_configuration()
        assert restored._record_next.isChecked()
        assert restored._sample_interval.value() == 10
        restored._record_next.setChecked(False)
        restored.controller.step()
        restored._sample_interval.setValue(1)
        restored._record_next.setChecked(True)
        assert restored.controller.recording is None
        assert not restored._save_recording_action.isEnabled()
        restored._reset_action.trigger()
        clock = Mock(return_value=1.0)
        monkeypatch.setattr(controller, "perf_counter", clock)
        restored.controller.start()
        clock.return_value = 1.16
        restored.controller._tick()
        restored.controller.pause()
        assert restored.controller.recording.sample_count == 4
        assert restored.controller.recording.last_step == 3
        save_dialog.return_value = ("", "")
        restored._save_recording_action.trigger()
        assert save_dialog.call_args.args[2] == "legacy.json"

        original_preset = legacy_path.read_bytes()
        save_dialog.return_value = (str(legacy_path), "JSON")
        restored._save_recording_action.trigger()
        assert legacy_path.read_bytes() == original_preset
        assert restored.controller.recording.unsaved
        assert "keep the preset" in warning.call_args.args[2]

        recording_folder = tmp_path / "recordings"
        recording_folder.mkdir()
        recording_path = recording_folder / legacy_path.name
        save_dialog.return_value = (str(recording_path), "JSON")
        restored._save_recording_action.trigger()
        assert RunRecording.load(recording_path).samples[-1].step == 3
    finally:
        restored.close()


def test_live_readings_clear_on_run_actions(
    application: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Clear all card values until the next scheduled sample, including same-config loads.

    :param application: Shared Qt application.
    :param tmp_path: Directory for isolated preferences and the preset.
    :param monkeypatch: Fixture to supply the preset and accept resets.
    """
    preferences = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    path = tmp_path / "defaults.json"
    path.write_text(DEFAULTS.to_json(), encoding="utf-8")
    monkeypatch.setattr(
        QFileDialog, "getOpenFileName", lambda *_, **__: (str(path), "JSON")
    )
    monkeypatch.setattr(
        QMessageBox, "question", lambda *_: QMessageBox.StandardButton.Discard
    )
    window = MainWindow(preferences)
    try:
        cards = window._monitor._cards
        assert all(not card.value.text() for card in cards)
        window.controller.set_measurement_options(2, 1.5)
        window._step_action.trigger()
        assert all(not card.value.text() for card in cards)
        buttons = {button.text(): button for button in window.findChildren(QPushButton)}
        for clear_readings in (
            buttons["Load"].click,
            buttons["Defaults"].click,
            window._reset_action.trigger,
        ):
            for _ in range(2):
                window._step_action.trigger()

            assert all(card.value.text() for card in cards)
            clear_readings()
            assert window.controller.measurements is None
            assert all(not card.value.text() for card in cards)
    finally:
        window.close()


def test_analysis_window_standard_close_shortcut(application: QApplication) -> None:
    """Close the active analysis window using the platform key binding.

    :param application: Shared Qt application.
    """
    window = AnalysisWindow()
    window.show()
    window.activateWindow()
    application.processEvents()
    try:
        QTest.keySequence(window, QKeySequence(QKeySequence.StandardKey.Close))
        assert not window.isVisible()
    finally:
        window.close()


def test_run_analysis_workspace(
    application: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Analyse a saved run, edit its threshold and keep it across a live reset.

    :param application: Shared Qt application.
    :param tmp_path: Directory for an isolated recording and preferences.
    :param monkeypatch: Fixture to intercept the PNG save dialog.
    """
    config = replace(DEFAULTS, population=2, seed=91, time_step=0.1)
    headings = np.zeros(2)
    initial = Snapshot(np.array([[1.0, 1.0], [1.0, 1.0]]), headings, 0)
    later = Snapshot(np.array([[1.0, 1.0], [3.0, 1.0]]), headings, 2)
    recorder = Recorder(config, 2, initial)
    recorder.capture(later)
    recorder.interrupted = True
    source = tmp_path / "recorded-run.json"
    original = b"".join(recorder.json_chunks())
    source.write_bytes(original)

    preferences = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    main_window = MainWindow(preferences)
    main_window.show()
    try:
        toolbar = main_window.findChild(QToolBar)
        command = next(
            action for action in toolbar.actions() if action.text() == "Analysis"
        )
        command.trigger()
        analysis = main_window._analysis_window
        assert analysis is not None
        assert analysis.isVisible()
        assert analysis.windowModality() == Qt.WindowModality.ApplicationModal
        assert analysis.windowFlags() & Qt.WindowType.WindowCloseButtonHint
        analysis_toolbar = analysis.findChild(QToolBar)
        assert analysis.toolBarArea(analysis_toolbar) == Qt.ToolBarArea.TopToolBarArea
        assert not analysis_toolbar.isMovable()
        assert [
            action.text()
            for action in analysis_toolbar.actions()
            if not action.isSeparator()
        ] == ["Open Recording", "Export Analysis", "Analysis Settings"]
        assert not analysis._export_action.isEnabled()
        tabs = analysis.findChild(QTabWidget)
        assert not tabs.isEnabled()

        main_window.controller.set_recording_interval(None)
        main_window.controller.start()
        analysis._file_dialog.fileSelected.emit(str(source))
        _wait_for_analysis(application, analysis)

        assert main_window.controller.running
        assert tabs.isEnabled()
        density = analysis._density_tab
        assert tabs.indexOf(density) == tabs.indexOf(analysis._replay_tab) + 1
        assert tabs.tabText(tabs.indexOf(density)) == "Density"
        previous_tab = tabs.currentWidget()
        export_density = analysis._density_export_button
        assert not export_density.isVisible()
        tabs.setCurrentWidget(density)
        application.processEvents()
        assert export_density.isVisible()
        controls = analysis._replay_controls
        assert export_density.parentWidget() is controls
        assert export_density.geometry().left() > controls._speed.geometry().right()
        assert "0–0.2 s" in density._interval.text()
        assert density._occupancy._map.size().width() == 128
        assert not density.grab().isNull()
        analysis._settings_action.trigger()
        dialog = analysis._settings_dialog
        assert {group.title() for group in dialog.findChildren(QGroupBox)} == {
            "Population behaviour",
            "Replay",
            "Spatial groups",
            "Rotational Order Detection",
            "Density maps",
        }
        analysis._density_columns.setValue(4)
        dialog.reject()
        assert density._occupancy._map.width() == 128

        analysis._settings_action.trigger()
        assert analysis._density_columns.value() == 128
        analysis._density_columns.setValue(4)
        analysis._density_rows.setValue(3)
        analysis._density_start.setValue(2)
        assert analysis._density_end.minimum() == 2
        dialog.findChild(QDialogButtonBox).button(
            QDialogButtonBox.StandardButton.Ok
        ).click()
        assert "Snapshot at 0.2 s" in density._interval.text()
        assert density._occupancy._map.width() == 4
        assert density._density._map.height() == 3
        maps = density._maps
        palette = maps.palette()
        palette.setColor(QPalette.ColorRole.Window, QColor("#303030"))
        palette.setColor(QPalette.ColorRole.Base, QColor("#202020"))
        palette.setColor(QPalette.ColorRole.Text, QColor("white"))
        maps.setPalette(palette)
        displayed_charts = maps.grab().toImage()
        expected_charts = density.capture_charts().toImage()
        assert expected_charts.size() == displayed_charts.size()
        assert displayed_charts.pixelColor(0, 0) == QColor("#8b8b8b")
        assert expected_charts.pixelColor(0, 0) == QColor("white")
        for column in (expected_charts.width() // 4, 3 * expected_charts.width() // 4):
            row = expected_charts.height() // 2
            assert displayed_charts.pixelColor(column, row) == QColor("#ffffcc")
            assert expected_charts.pixelColor(column, row) == QColor("#ffffcc")

        assert maps.palette().base().color() == QColor("#202020")
        destination = tmp_path / "density.png"
        with monkeypatch.context() as picker:
            picker.setattr(QFileDialog, "open", Mock())
            export_density.click()
            export_dialog = next(
                child
                for child in analysis.findChildren(QFileDialog)
                if child.windowTitle() == "Export charts"
            )
            assert export_dialog.testOption(QFileDialog.Option.DontUseNativeDialog)
            assert export_dialog.selectedFiles()[0].endswith("recorded-run-density.png")
            export_dialog.fileSelected.emit(str(destination))
            assert (
                QImage(str(destination)).convertToFormat(expected_charts.format())
                == expected_charts
            )

        preset_path = tmp_path / "analysis-preset.json"
        with monkeypatch.context() as picker:
            picker.setattr(
                QFileDialog, "getSaveFileName", lambda *_, **__: (str(preset_path), "")
            )
            picker.setattr(
                QFileDialog, "getOpenFileName", lambda *_, **__: (str(preset_path), "")
            )
            analysis._settings_action.trigger()
            analysis._trajectory_duration_control.setValue(4.5)
            buttons = dialog.findChild(QDialogButtonBox)
            by_label = {button.text(): button for button in buttons.buttons()}
            by_label["Save"].click()
            assert json.loads(preset_path.read_text())["settings"]["grid_columns"] == 4
            buttons.button(QDialogButtonBox.StandardButton.Reset).click()
            assert analysis._density_columns.value() == 128
            assert analysis._density_start.value() == 1
            assert analysis._density_end.value() == 2
            assert analysis._trajectory_duration_control.value() == 2.0
            by_label["Load"].click()
            assert analysis._density_columns.value() == 4
            assert analysis._density_start.value() == 2
            assert analysis._trajectory_duration_control.value() == 4.5
            data = json.loads(preset_path.read_text())
            del data["settings"]["end_sample"]
            preset_path.write_text(json.dumps(data), encoding="utf-8")
            by_label["Load"].click()
            assert analysis._density_start.value() == 2
            assert analysis._density_end.value() == 2

            del data["settings"]["start_sample"]
            preset_path.write_text(json.dumps(data), encoding="utf-8")
            by_label["Load"].click()
            assert analysis._density_start.value() == 1
            assert analysis._density_end.value() == 2
            picker.setattr(QFileDialog, "getOpenFileName", lambda *_, **__: ("", ""))
            picker.setattr(QFileDialog, "getSaveFileName", lambda *_, **__: ("", ""))
            raise_analysis = Mock()
            raise_settings = Mock()
            activate_settings = Mock()
            picker.setattr(analysis, "raise_", raise_analysis)
            picker.setattr(dialog, "raise_", raise_settings)
            picker.setattr(dialog, "activateWindow", activate_settings)
            application.processEvents()
            for name in ("Load", "Save"):
                raise_analysis.reset_mock()
                raise_settings.reset_mock()
                activate_settings.reset_mock()
                by_label[name].click()
                activate_settings.assert_not_called()
                application.processEvents()
                raise_analysis.assert_called_once_with()
                raise_settings.assert_called_once_with()
                activate_settings.assert_called_once_with()
                assert analysis._trajectory_duration_control.value() == 4.5

            assert dialog.isVisible()
            dialog.reject()
            assert analysis._trajectory_duration == 2.0

        tabs.setCurrentWidget(previous_tab)
        assert tabs.tabText(tabs.indexOf(analysis._settings)) == "Settings"
        metadata = analysis._metadata
        assert tabs.tabText(tabs.indexOf(metadata)) == "Metadata"
        metadata_rows = {
            metadata.item(row, 0).text(): row for row in range(metadata.rowCount())
        }
        assert metadata.item(metadata_rows["Filename"], 1).text() == source.name
        assert metadata.item(metadata_rows["Seed"], 1).text() == "91"
        assert metadata.item(metadata_rows["Recorded time (s)"], 1).text() == "0–0.2"
        assert (
            "Recording interrupted"
            in metadata.item(metadata_rows["Coverage"], 1).text()
        )
        settings = {
            analysis._settings.item(row, 0).text(): analysis._settings.item(
                row, 1
            ).text()
            for row in range(analysis._settings.rowCount())
        }
        assert settings["Fish"] == "2"
        assert settings["Seed"] == "91"
        assert settings["Time step (s)"] == "0.1"
        assert settings["Boundary"] == config.boundary.value
        samples = analysis._samples
        assert samples.rowCount() == 2
        assert samples.data(samples.index(1, 0)) == "2"
        assert samples.data(samples.index(1, 1)) == "0.2"
        assert samples.data(samples.index(0, 3)) == "Unavailable"
        assert samples.data(samples.index(1, 7)) == "0"
        assert analysis._summary.item(5, 5).text() == "0.5"
        assert analysis._summary.item(5, 7).text() == "0.5"
        assert not analysis._chart.grab().isNull()

        assert analysis._cancel.isVisible()
        assert not analysis._cancel.isEnabled()
        layout = analysis.centralWidget().layout()
        layout.activate()
        idle_geometry = tabs.geometry()
        analysis._threshold.setValue(3.0)
        layout.activate()
        assert analysis._cancel.isEnabled()
        assert tabs.geometry() == idle_geometry
        _wait_for_analysis(application, analysis)
        assert analysis._cancel.isVisible()
        assert not analysis._cancel.isEnabled()
        assert analysis._progress.isVisible()
        assert analysis._progress.value() == 100
        assert analysis._status.text() == "Analysis complete."
        assert tabs.geometry() == idle_geometry
        assert samples.data(samples.index(1, 7)) == "1"
        assert metadata.item(metadata_rows["Encounter threshold (BL)"], 1).text() == "3"
        assert analysis._summary.item(5, 5).text() == "1"
        assert analysis._summary.item(5, 7).text() == "0"
        assert source.read_bytes() == original

        main_window._reset()
        assert samples.rowCount() == 2
        assert samples.data(samples.index(1, 7)) == "1"

        invalid = tmp_path / "preset.json"
        invalid.write_text(config.to_json(), encoding="utf-8")
        analysis._file_dialog.fileSelected.emit(str(invalid))
        _wait_for_analysis(application, analysis)
        assert "A ShoalSim run recording is required." in analysis._status.text()
        assert analysis._progress.isVisible()
        assert analysis._progress.value() == 0
        assert samples.rowCount() == 2
    finally:
        if main_window._analysis_window is not None:
            main_window._analysis_window.close()

        main_window.close()


def _wait_for_analysis(application: QApplication, window: AnalysisWindow) -> None:
    """
    Process Qt events until the background analysis result has been handled.

    :param application: Shared Qt application.
    :param window: Workspace executing the analysis.
    """
    for _ in range(200):
        if window._job is None:
            return

        QTest.qWait(10)
        application.processEvents()

    pytest.fail("The run analysis did not finish.")


def test_analysis_replay_navigation(
    application: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Navigate between the recorded scene and measurements on a shared clock.

    :param application: Shared Qt application.
    :param tmp_path: Directory for a recording with known observation times.
    :param monkeypatch: Fixture for bypassing the platform save picker.
    """
    config = replace(DEFAULTS, population=2, time_step=0.1)
    headings = np.zeros(2)
    initial = Snapshot(np.ones((2, 2)), headings, 0)
    recorder = Recorder(config, 10, initial)
    for step in (10, 20, 30):
        recorder.capture(Snapshot(np.array([[1.0, 1.0], [step, 1.0]]), headings, step))

    source = tmp_path / "replay.json"
    source.write_bytes(b"".join(recorder.json_chunks()))
    window = AnalysisWindow()
    window.show()
    replay = window._replay
    chart = window._chart
    controls = window._replay_controls
    tabs = window._tabs
    replay_view = window._replay_view
    now = 0.0
    replay._clock = lambda: now
    try:
        transport_buttons = controls.findChildren(QToolButton)
        assert len(transport_buttons) == 8
        for button in transport_buttons:
            assert not button.icon().isNull()
            assert button.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonIconOnly
            assert button.accessibleName() == button.toolTip()
            assert button.accessibleName()

        assert not controls.isEnabled()
        assert not tabs.isEnabled()
        assert replay_view._snapshot is None
        assert chart._marker_position(chart._plot_area()) is None

        window._load(str(source))
        _wait_for_analysis(application, window)
        time_series_tab = tabs.currentWidget()
        assert controls._play.isEnabled()
        assert not controls._rewind.isEnabled()
        assert not controls._pause.isEnabled()
        assert "Rotational order (unitless)  Unavailable" in chart.replay_readings()

        chart_actions = (
            window._select_charts,
            window._reset_zoom,
            window._chart_export_button,
        )
        application.processEvents()
        previous = controls._speed
        for action in chart_actions:
            assert action.isVisible()
            assert action.parentWidget() is controls
            assert action.geometry().left() > previous.geometry().right()
            previous = action

        export_view = window._view_export_button
        zoom = window._replay_zoom
        assert not export_view.isVisible()
        assert not zoom.isVisible()
        tabs.setCurrentWidget(window._replay_tab)
        assert all(not action.isVisible() for action in chart_actions)
        assert export_view.isVisible()
        assert zoom.isVisible()
        assert replay_view._snapshot is replay.sample

        original_palette = window._replay_tab.palette()
        for background in (QColor("#eeeeee"), QColor("#242424")):
            palette = QPalette(original_palette)
            palette.setColor(QPalette.ColorRole.Window, background)
            window._replay_tab.setPalette(palette)
            assert replay_view.grab().toImage().pixelColor(0, 0) == background

        window._replay_tab.setPalette(original_palette)

        fitted_domain, fitted_scale = replay_view._domain_geometry()
        start = replay_view._view_area().center().toPoint()
        destination = start + QPoint(35, 30)
        zoom.setValue(400)
        zoomed_domain, zoomed_scale = replay_view._domain_geometry()
        assert zoomed_scale == pytest.approx(4 * fitted_scale)
        assert zoomed_domain.center() == fitted_domain.center()
        QTest.mousePress(replay_view, Qt.MouseButton.LeftButton, pos=start)
        assert replay_view.cursor().shape() == Qt.CursorShape.ClosedHandCursor
        QTest.mouseMove(replay_view, destination)
        QTest.mouseRelease(replay_view, Qt.MouseButton.LeftButton, pos=destination)
        assert replay_view.cursor().shape() == Qt.CursorShape.OpenHandCursor
        panned_domain, _ = replay_view._domain_geometry()
        assert panned_domain.center() != zoomed_domain.center()
        assert panned_domain.contains(replay_view._view_area())
        assert replay.index == 0
        live_view = replay_view.grab().toImage()
        replay_destination = tmp_path / "replay-view.png"
        capture = Mock(wraps=replay_view.capture_frame)
        monkeypatch.setattr(replay_view, "capture_frame", capture)
        with monkeypatch.context() as picker:
            picker.setattr(QFileDialog, "open", Mock())
            reactivate = Mock()
            picker.setattr(window, "activateWindow", reactivate)
            export_view.click()
            dialog = next(
                child
                for child in window.findChildren(QFileDialog)
                if child.windowTitle() == "Export View"
            )
            dialog.reject()
            application.processEvents()
            reactivate.assert_called_once_with()
            assert not replay_destination.exists()

            export_view.click()
            dialog = next(
                child
                for child in window.findChildren(QFileDialog)
                if child.windowTitle() == "Export View" and child is not dialog
            )
            dialog.fileSelected.emit(str(replay_destination))
            dialog.done(QDialog.DialogCode.Accepted)

        assert capture.call_args.args[2] == "Time 0 s · Sample 1 of 4 · Step 0"
        exported_view = QImage(str(replay_destination), "PNG")
        assert not exported_view.isNull()
        assert (exported_view.width(), exported_view.height()) == (1200, 600)
        assert exported_view.pixelColor(0, 0) == QColor("white")
        assert exported_view.pixelColor(600, 300) == QColor("#163642")
        assert replay_view.grab().toImage() == live_view
        assert replay_view._domain_geometry()[0] == panned_domain
        controls._play.click()
        now = 1.1
        replay.advance()
        assert replay_view._snapshot is replay.sample
        assert replay.sample.step == 10
        assert controls._scrubber.value() == 1
        tabs.setCurrentWidget(time_series_tab)
        chart.grab()
        plot = chart._plot
        now = 2.1
        replay.advance()
        assert replay.direction == PlaybackDirection.FORWARD
        assert chart._replay_index == 2
        assert replay_view._snapshot.step == 10
        chart.grab()
        assert chart._plot is plot

        window._select_charts.click()
        dialog = window._chart_selection
        dialog._options[(3,)].click()
        dialog.findChild(QDialogButtonBox).button(
            QDialogButtonBox.StandardButton.Ok
        ).click()
        assert chart._replay_index == 2
        assert replay.direction == PlaybackDirection.FORWARD
        area = chart._plot_area()
        target = area.center().toPoint()
        target.setX(round(area.left() + area.width() / 3))
        QTest.mouseClick(chart, Qt.MouseButton.LeftButton, pos=target)
        assert replay.direction == PlaybackDirection.PAUSED
        assert replay.time == 1
        assert controls._scrubber.value() == 1
        assert chart._marker_position(area) == pytest.approx(
            area.left() + area.width() / 3
        )
        tabs.setCurrentWidget(window._replay_tab)
        assert replay_view._snapshot is replay.sample

        controls._scrubber.setValue(2)
        assert replay_view._snapshot.step == 20
        assert replay_view._domain_geometry()[0] == panned_domain
        zoom.setValue(100)
        assert replay_view._domain_geometry() == (fitted_domain, fitted_scale)
        QTest.mousePress(replay_view, Qt.MouseButton.LeftButton, pos=start)
        QTest.mouseMove(replay_view, destination)
        QTest.mouseRelease(replay_view, Qt.MouseButton.LeftButton, pos=destination)
        assert replay_view._domain_geometry()[0] == fitted_domain
        window._threshold.setValue(3.0)
        _wait_for_analysis(application, window)
        assert replay.time == 2
        assert replay_view._snapshot is replay.sample
        assert chart._replay_index == 2

        trails = window._show_trajectories
        assert not trails.isChecked()
        assert not replay_view._history
        trails.click()
        assert [sample.step for sample in replay_view._history] == [0, 10, 20]
        replay_view.grab()
        window._settings_action.trigger()
        window._trajectory_duration_control.setValue(1.0)
        window._settings_dialog.accept()
        assert [sample.step for sample in replay_view._history] == [10, 20]
        replay.step(-1)
        assert [sample.step for sample in replay_view._history] == [0, 10]
        replay_view.grab()
        trails.click()
        assert not replay_view._history
        replay.step(1)

        tabs.setCurrentWidget(time_series_tab)
        area = chart._plot_area()
        centre = area.center()
        wheel = QWheelEvent(
            centre,
            chart.mapToGlobal(centre.toPoint()).toPointF(),
            QPoint(),
            QPoint(0, 480),
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.NoScrollPhase,
            False,
        )
        QApplication.sendEvent(chart, wheel)
        zoomed = chart._time_range
        assert zoomed[1] - zoomed[0] < 3
        assert chart._marker_position(area) is not None

        destination = tmp_path / "replay-chart.png"
        palette = chart.palette()
        palette.setColor(QPalette.ColorRole.Base, QColor("#202020"))
        chart.setPalette(palette)
        live_size = chart.size()
        assert chart.grab().toImage().pixelColor(0, 0) == QColor("#202020")
        window._select_charts.click()
        selection = window._chart_selection
        assert selection.isVisible()
        selection.findChild(QDialogButtonBox).button(
            QDialogButtonBox.StandardButton.Ok
        ).click()
        assert not selection.isVisible()
        expected = chart.capture_chart().toImage()

        dialogs = set(window.findChildren(QFileDialog))
        window._chart_export_button.click()
        application.processEvents()
        (picker,) = set(window.findChildren(QFileDialog)) - dialogs
        assert picker.isVisible()
        assert QApplication.activeModalWidget() is picker
        assert picker.testOption(QFileDialog.Option.DontUseNativeDialog)
        assert Path(picker.selectedFiles()[0]).resolve() == destination.resolve()
        picker.findChild(QDialogButtonBox).button(
            QDialogButtonBox.StandardButton.Save
        ).click()
        application.processEvents()
        assert QApplication.activeModalWidget() is window
        exported = QImage(str(destination), "PNG")
        assert not exported.isNull()
        assert exported.convertToFormat(expected.format()) == expected
        assert (exported.width(), exported.height()) == (1200, 600)
        assert exported.pixelColor(0, 0) == QColor("white")
        assert chart.size() == live_size
        assert chart.palette().base().color() == QColor("#202020")
        assert chart._time_range == zoomed

        start = centre.toPoint()
        finish = start + QPoint(80, 0)
        QTest.mousePress(chart, Qt.MouseButton.LeftButton, pos=start)
        QTest.mouseMove(chart, finish)
        QTest.mouseRelease(chart, Qt.MouseButton.LeftButton, pos=finish)
        assert replay.index == 2
        assert chart._time_range != zoomed
        panned = chart._time_range
        controls._end.click()
        assert replay.time == 3
        assert chart._marker_position(area) is None
        assert chart._time_range == panned

        chart.reset_range()
        window.resize(window.width() + 120, window.height())
        application.processEvents()
        assert chart._marker_position(chart._plot_area()) == chart._plot_area().right()
        controls._rewind.click()
        now = 3.15
        replay.advance()
        assert chart._replay_index == 2
        window.close()
        assert replay.direction == PlaybackDirection.PAUSED
        assert not replay._timer.isActive()
    finally:
        window.close()


def test_analysis_settings_preview_and_cancel(
    application: QApplication, tmp_path: Path
) -> None:
    """
    Preview both thresholds and restore the opening values on cancellation.

    :param application: Shared Qt application.
    :param tmp_path: Directory for a recording with a known fish separation.
    """
    config = replace(DEFAULTS, population=2)
    separation = DEFAULT_GROUP_DISTANCE + 1.0
    positions = np.array([[5.0, 5.0], [5.0 + separation, 5.0]])
    headings = np.zeros(2)
    recorder = Recorder(config, 10, Snapshot(positions, headings, 0))
    recorder.capture(Snapshot(positions, headings, 10))
    source = tmp_path / "settings.json"
    source.write_bytes(b"".join(recorder.json_chunks()))

    window = AnalysisWindow()
    window.show()
    try:
        window._load(str(source))
        _wait_for_analysis(application, window)
        window._replay.seek(1)
        sample = window._replay.sample
        view = window._replay_view
        window._tabs.setCurrentWidget(window._replay_tab)
        view.grab()
        assert not view._group_outlines

        window._settings_action.trigger()
        assert window._settings_dialog.isVisible()
        window._group_distance.setValue(separation)
        _wait_for_analysis(application, window)
        view.grab()
        assert view._group_outlines
        window._threshold.setValue(3.5)
        window._threshold.setValue(4.0)
        _wait_for_analysis(application, window)
        assert window._analysis.encounter_distance == 4.0
        assert window._replay.sample is sample

        window._threshold.setValue(5.0)
        window._settings_dialog.reject()
        _wait_for_analysis(application, window)
        view.grab()
        assert not view._group_outlines
        assert window._analysis.encounter_distance == 1.0
        assert window._replay.sample is sample

        window._settings_action.trigger()
        window._group_distance.setValue(separation)
        window._settings_dialog.accept()
        window._settings_action.trigger()
        assert window._group_distance.value() == separation
    finally:
        window._settings_dialog.reject()
        window.close()


def test_groups_and_population_follow_replay_and_settings(
    application: QApplication, tmp_path: Path
) -> None:
    """
    Keep measurements, population comparison and painted group IDs synchronised.

    :param application: Shared Qt application.
    :param tmp_path: Directory for a recording with changing group membership.
    """
    config = replace(DEFAULTS, population=3)
    headings = np.zeros(3)
    initial = Snapshot(np.array([[5, 5], [20, 5], [20.5, 5]]), headings, 0)
    final = Snapshot(np.array([[5, 5], [12, 5], [20.5, 5]]), headings, 10)
    recorder = Recorder(config, 10, initial)
    recorder.capture(final)
    source = tmp_path / "groups.json"
    source.write_bytes(b"".join(recorder.json_chunks()))

    window = AnalysisWindow()
    window.show()
    try:
        window._load(str(source))
        _wait_for_analysis(application, window)
        tab = window._groups_tab
        population_tab = window._population_tab
        tabs = window._tabs
        groups_index = tabs.indexOf(tab)
        assert tabs.tabText(groups_index) == "Groups"
        assert tabs.widget(groups_index + 1) is population_tab
        assert tabs.tabText(groups_index + 1) == "Population"
        window._tabs.setCurrentWidget(tab)
        assert tab._structure.text() == "Grouped %  66.7%  ·  Mean Group Size  2"
        assert tab._groups.rowCount() == 1
        item = tab._groups.item(0, 0)
        assert item.text() == group_label(0)
        assert item.background().color() == group_colour(0)
        window._tabs.setCurrentWidget(population_tab)
        assert population_tab._comparison.item(5, 1).text() == "1"
        assert population_tab._comparison.item(5, 4).text() == "1"

        replay_view = window._replay_view
        window._tabs.setCurrentWidget(window._replay_tab)
        assert replay_view._groups is window._spatial_groups
        assert not replay_view.grab().isNull()
        assert set(replay_view._group_outlines) == {1}

        overlays = {
            box.text(): box for box in window._replay_tab.findChildren(QCheckBox)
        }
        boundaries = overlays["Show group boundaries"]
        identifiers = overlays["Show group identifiers"]
        assert boundaries.isChecked()
        assert identifiers.isChecked()
        both_visible = replay_view.grab().toImage()
        boundaries.click()
        identifiers_only = replay_view.grab().toImage()
        identifiers.click()
        both_hidden = replay_view.grab().toImage()
        boundaries.click()
        boundaries_only = replay_view.grab().toImage()
        assert both_visible != identifiers_only
        assert identifiers_only != both_hidden
        assert boundaries_only != both_hidden
        assert both_visible != boundaries_only
        identifiers.click()
        assert replay_view.grab().toImage() == both_visible

        centres = overlays["Show group centres and directions"]
        assert not centres.isChecked()
        centres.click()
        assert replay_view.grab().toImage() != both_visible
        centres.click()
        assert replay_view.grab().toImage() == both_visible

        connectivity = overlays["Show neighbour connectivity"]
        assert not connectivity.isChecked()
        window._group_distance.setValue(16)
        _wait_for_analysis(application, window)
        without_links = replay_view.grab().toImage()
        connectivity.click()
        assert replay_view.grab().toImage() != without_links
        window._group_distance.setValue(0.25)
        _wait_for_analysis(application, window)
        no_connections = replay_view.grab().toImage()
        connectivity.click()
        assert replay_view.grab().toImage() == no_connections
        window._group_distance.setValue(DEFAULT_GROUP_DISTANCE)
        _wait_for_analysis(application, window)
        assert replay_view.grab().toImage() == both_visible

        window._replay.seek(1)
        window._tabs.setCurrentWidget(tab)
        assert tab._structure.text() == (
            "Grouped %  0.0%  ·  Mean Group Size  Unavailable"
        )
        assert tab._groups.rowCount() == 0
        window._tabs.setCurrentWidget(population_tab)
        assert population_tab._comparison.item(0, 2).text() == "Unavailable"

        window._tabs.setCurrentWidget(tab)

        window._group_distance.setValue(8)
        _wait_for_analysis(application, window)
        assert tab._groups.rowCount() == 1
        assert tab._groups.item(0, 0).text() == group_label(0)
        window._threshold.setValue(8)
        _wait_for_analysis(application, window)
        window._tabs.setCurrentWidget(population_tab)
        assert population_tab._comparison.item(5, 1).text() == "1"
        assert population_tab._comparison.item(5, 4).text() == "1"
        assert window._replay.index == 1
    finally:
        window.close()


def test_trajectory_links_preserve_fish_identity_and_break_at_periodic_edges(
    application: QApplication,
) -> None:
    """Draw all recorded points and skip links that would cross a periodic seam."""
    config = replace(DEFAULTS, width=10, height=10, boundary=Boundary.PERIODIC)
    first = Snapshot(np.array([[9, 2], [3, 8]]), np.zeros(2), 0)
    second = Snapshot(np.array([[1, 2], [4, 8]]), np.zeros(2), 10)
    view = Viewport(config, first)
    try:
        view.display(config, second, running=False, history=(first, second))
        painter = Mock()
        view._draw_trajectories(painter, QRectF(0, 0, 100, 100), 10)
        lines = painter.drawLines.call_args.args[0]
        assert [(line.x1(), line.y1(), line.x2(), line.y2()) for line in lines] == [
            (30, 20, 40, 20)
        ]
        points = painter.drawPoints.call_args.args[0]
        assert [(point.x(), point.y()) for point in points] == [
            (90, 80),
            (30, 20),
            (10, 80),
            (40, 20),
        ]
    finally:
        view.close()


@pytest.mark.parametrize(
    ("boundary", "positions", "segments"),
    [
        (
            Boundary.ENCLOSED,
            [(1, 5), (3, 5), (5, 5)],
            [(10, 50, 30, 50), (30, 50, 50, 50)],
        ),
        (Boundary.PERIODIC, [(1, 5), (9, 5)], [(10, 50, -10, 50), (110, 50, 90, 50)]),
        (
            Boundary.PERIODIC,
            [(1, 1), (9, 9)],
            [
                (10, 90, -10, 110),
                (10, -10, -10, 10),
                (110, 90, 90, 110),
                (110, -10, 90, 10),
            ],
        ),
    ],
)
def test_replay_connectivity_uses_direct_links_and_wraps(
    application: QApplication,
    boundary: Boundary,
    positions: list[tuple[float, float]],
    segments: list[tuple[int, int, int, int]],
) -> None:
    """Draw direct links, including the periodic copies clipped at arena edges."""
    config = replace(DEFAULTS, width=10, height=10, boundary=boundary)
    sample = Snapshot(np.array(positions), np.zeros(len(positions)), 0)
    groups = identify_groups(sample, config, SpatialGroupSettings(3.0))
    view = Viewport(config, sample)
    painter = Mock()
    try:
        view._draw_neighbour_connections(painter, groups, QRectF(0, 0, 100, 100), 10)
        painter.drawPath.assert_called_once()
        path = painter.drawPath.call_args.args[0]
        points = [path.elementAt(i) for i in range(path.elementCount())]
        assert [
            (start.x, start.y, end.x, end.y)
            for start, end in zip(points[::2], points[1::2])
        ] == segments
    finally:
        view.close()


@pytest.mark.parametrize(
    ("positions", "headings", "centre_x", "direction_visible"),
    [
        ([(9.5, 5), (0.5, 5)], [0, 0], 0.0, True),
        ([(9.5, 5), (0.5, 5)], [0, np.pi], 0.0, False),
        ([(0, 5), (5, 5)], [0, 0], None, False),
    ],
)
def test_replay_group_centres_respect_periodicity_and_heading_agreement(
    application: QApplication,
    positions: list[tuple[float, float]],
    headings: list[float],
    centre_x: float | None,
    direction_visible: bool,
) -> None:
    """Paint wraparound centres and suppress undefined centres or directions."""
    config = replace(DEFAULTS, width=10, height=10, boundary=Boundary.PERIODIC)
    sample = Snapshot(np.array(positions), np.array(headings), 0)
    groups = identify_groups(sample, config, SpatialGroupSettings(5.0))
    view = Viewport(config, sample)
    painter = Mock()
    painter.fontMetrics().horizontalAdvance.return_value = 50
    painter.fontMetrics().height.return_value = 12
    painter.fontMetrics().ascent.return_value = 9
    painter.fontMetrics().descent.return_value = 3
    try:
        view._draw_group_centres(painter, groups, QRectF(0, 0, 100, 100), 10)
        assert painter.drawLine.called == direction_visible
        if centre_x is None:
            painter.drawEllipse.assert_not_called()
            painter.drawText.assert_not_called()
        else:
            centres = [call.args[0] for call in painter.drawEllipse.call_args_list]
            assert any(point.x() == centre_x and point.y() == 50 for point in centres)
            assert any(point.x() == 100 and point.y() == 50 for point in centres)
            if direction_visible:
                start, tip = painter.drawLine.call_args_list[0].args
                assert tip.x() > start.x()
                assert tip.y() == start.y()
    finally:
        view.close()


def test_group_charts_follow_replay_and_group_distance(
    application: QApplication, tmp_path: Path
) -> None:
    """
    Plot differing weights, unavailable readings and revised connectivity.

    :param application: Shared Qt application.
    :param tmp_path: Directory for a recording with changing group membership.
    """
    config = replace(DEFAULTS, population=6)
    headings = np.array([0, 0, 0, 0, np.pi, np.pi])
    initial = np.array([[5, 5], [6, 5], [20, 5], [21, 5], [22, 5], [35, 5]])
    separated = np.column_stack((5 + np.arange(6) * 6, np.full(6, 5)))
    recorder = Recorder(config, 10, Snapshot(initial, headings, 0))
    recorder.capture(Snapshot(separated, headings, 10))
    source = tmp_path / "group-charts.json"
    source.write_bytes(b"".join(recorder.json_chunks()))

    window = AnalysisWindow()
    window.show()
    try:
        window._load(str(source))
        _wait_for_analysis(application, window)
        chart = window._chart
        assert chart._columns == (0, 1)
        dialog = window._chart_selection
        window._select_charts.click()
        assert dialog.isVisible()
        assert {group.title() for group in dialog.findChildren(QGroupBox)} == {
            "Whole-population behaviour",
            "Population spatial structure",
            "Aggregate group behaviour and comparisons",
        }
        default = dialog._options[(0, 1)]
        number_of_groups = dialog._options[(6,)]
        assert default.isChecked()
        number_of_groups.click()
        assert [box for box in dialog._options.values() if box.isChecked()] == [
            number_of_groups
        ]
        assert chart._columns == (0, 1)
        buttons = dialog.findChild(QDialogButtonBox)
        buttons.button(QDialogButtonBox.StandardButton.Cancel).click()
        assert not dialog.isVisible()
        assert chart._columns == (0, 1)

        window._select_charts.click()
        assert default.isChecked()
        number_of_groups.click()
        buttons.button(QDialogButtonBox.StandardButton.Ok).click()
        assert not dialog.isVisible()
        np.testing.assert_array_equal(chart._values[:, 0], [2, 0])
        window._select_charts.click()
        assert number_of_groups.isChecked()
        dialog._options[(0, 11, 12)].click()
        buttons.button(QDialogButtonBox.StandardButton.Ok).click()
        np.testing.assert_allclose(chart._values[0], [1 / 3, 2 / 3, 3 / 5])
        assert np.isnan(chart._values[1, 1:]).all()

        area = chart._plot_area()
        target = area.center().toPoint()
        target.setX(int(area.right()) - 1)
        QTest.mouseClick(chart, Qt.MouseButton.LeftButton, pos=target)
        assert window._replay.index == 1
        assert chart.replay_readings().count("Unavailable") == 2
        assert not chart.grab().isNull()

        window._group_distance.setValue(6)
        _wait_for_analysis(application, window)
        assert window._replay.index == 1
        np.testing.assert_allclose(chart._values[1], [1 / 3] * 3)
    finally:
        window.close()


def test_export_dialog_applies_dataset_and_group_distance(
    application: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Export selected datasets through the window with the replay group distance.

    :param application: Shared Qt application.
    :param tmp_path: Directory for the recording and exported workbook.
    :param monkeypatch: Fixture for bypassing the platform save picker.
    """
    config = replace(DEFAULTS, population=2)
    initial = Snapshot(np.array([[1.0, 1.0], [3.0, 1.0]]), np.zeros(2), 0)
    recorder = Recorder(config, 1, initial)
    source = tmp_path / "replay.json"
    source.write_bytes(b"".join(recorder.json_chunks()))
    window = AnalysisWindow()
    window.show()
    try:
        window._load(str(source))
        _wait_for_analysis(application, window)
        window._group_distance.setValue(2.0)
        _wait_for_analysis(application, window)
        destination_picker = Mock()
        monkeypatch.setattr(window._export_dialog, "open", destination_picker)

        window._export_action.trigger()
        assert window._export_options.isVisible()
        checkboxes = window._export_datasets
        assert {
            dataset for dataset, checkbox in checkboxes.items() if checkbox.isChecked()
        } == {
            ExportDataset.WHOLE_POPULATION,
            ExportDataset.GROUPS,
            ExportDataset.GROUP_AGGREGATES,
            ExportDataset.GROUP_RELATIONSHIPS,
            ExportDataset.EVENT_TIMELINE,
        }
        proceed = window._export_options_buttons.button(
            QDialogButtonBox.StandardButton.Ok
        )
        for checkbox in checkboxes.values():
            checkbox.setChecked(False)

        assert not proceed.isEnabled()
        destination_picker.assert_not_called()
        checkboxes[ExportDataset.GROUPS].setChecked(True)
        assert proceed.isEnabled()
        proceed.click()
        destination_picker.assert_called_once_with()
        destination = tmp_path / "export.xlsx"
        window._export_dialog.fileSelected.emit(str(destination))
        for _ in range(200):
            if window._export_job is None:
                break

            QTest.qWait(10)
            application.processEvents()

        assert window._status.text() == "Analytical data exported."
        workbook = load_workbook(destination, read_only=True)
        try:
            assert workbook.sheetnames == ["Groups", "Settings", "Metadata"]
            assert workbook["Groups"]["D2"].value == "G1"
            assert dict(workbook["Metadata"].values)["Group distance (BL)"] == 2
        finally:
            workbook.close()
    finally:
        window.close()
