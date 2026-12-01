"""Exercise the Qt desktop workflow with isolated preferences."""

import tomllib
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from PySide6.QtCore import QSettings
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QLabel,
    QPushButton,
    QToolButton,
)

from shoalsim.application import MainWindow
from shoalsim.configuration import DEFAULTS, Configuration


@pytest.fixture(scope="module")
def application() -> QApplication:
    """
    Create the Qt application for desktop tests.

    :return: Test-owned application instance.
    """
    return QApplication([])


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
        assert (
            window.viewport.parentWidget().height()
            - (window.viewport.y() + window.viewport.height())
            == gutter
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
            QFileDialog, "getSaveFileName", lambda *_: (str(path), "JSON")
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
            QFileDialog, "getOpenFileName", lambda *_: (str(path), "JSON")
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
        assert not window.editor.isEnabled()
        assert all(not button.isEnabled() for button in controls)
        assert not seed_button.isEnabled()
        QTest.qWait(1150)
        assert window.viewport.render_rate is not None
        window._pause_action.trigger()
        paused_step = window.controller.simulation.snapshot.step
        assert paused_step > 0
        assert window._step_action.isEnabled()
        assert window.editor.isEnabled()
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
        QFileDialog, "getOpenFileName", lambda *_: (str(preset_path), "JSON")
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
        assert save_dialog.call_args.args[2] == str(preset_path)
        assert Configuration.load(preset_path) == config

        restored._restore_defaults()
        restored._save_settings()
        assert save_dialog.call_args.args[2] == "shoalsim-settings.json"
    finally:
        restored.close()
