"""ShoalSim desktop window and application entry point."""

import sys
from pathlib import Path
from secrets import randbelow

from PySide6.QtCore import (
    QByteArray,
    QSettings,
    QSignalBlocker,
    Qt,
)
from PySide6.QtGui import QCloseEvent, QIcon, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QSplitter,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from shoalsim.analysis.measurement import (
    DEFAULT_ENCOUNTER_DISTANCE,
    DEFAULT_MEASUREMENT_INTERVAL,
)
from shoalsim.model.configuration import (
    DEFAULTS,
    MODEL_VERSION,
    NUMERIC_CONTROLS,
    Configuration,
)
from shoalsim.persistence.preset import MAX_INTERVAL, Preset, RecordingSettings
from shoalsim.ui.analysis.analysis_window import AnalysisWindow
from shoalsim.ui.main.controller import Controller
from shoalsim.ui.main.monitor import LiveMonitor
from shoalsim.ui.main.parameters import ParameterEditor
from shoalsim.ui.shared.viewport import DISPLAY_RATES, Viewport
from shoalsim.version import application_version

ICON_SIZE = 48
PRESET_PREFERENCE = "active_preset"
SPLITTER_PREFERENCE = "simulation_settings_splitter"
MEASUREMENT_INTERVAL_PREFERENCE = "measurement_interval"
ENCOUNTER_DISTANCE_PREFERENCE = "encounter_distance"
PLAYBACK_RATES = (0.25, 0.5, 1.0, 2.0, 4.0)


def _application_icon() -> QIcon:
    """
    Load the vector icon packaged with the application.

    :return: ShoalSim icon suitable for the header and application window.
    """
    return QIcon(str(Path(__file__).resolve().parents[2] / "assets" / "shoalsim.svg"))


class MainWindow(QMainWindow):
    """Coordinate simulation settings, transport and live display."""

    def __init__(self, preferences: QSettings) -> None:
        """
        Build and restore the desktop window.

        :param preferences: Storage for local interface preferences.
        """
        super().__init__()
        self.setWindowTitle("ShoalSim")
        self.setWindowIcon(_application_icon())
        self.resize(1390, 800)
        self._preferences = preferences
        self._analysis_window: AnalysisWindow | None = None
        self._preset_path: Path | None = None
        self._preset_modified = False
        self.controller = Controller(DEFAULTS, self)
        self.editor = ParameterEditor()
        self.viewport = Viewport(DEFAULTS, self.controller.simulation.snapshot)
        self._monitor = LiveMonitor()
        self._run_info = QLabel()
        self._run_info.setWordWrap(True)
        self._run_info.setTextFormat(Qt.TextFormat.PlainText)
        self._active_status = QLabel()
        self._settings_panel = QWidget()
        self._main_splitter = QSplitter(Qt.Orientation.Horizontal)
        self._layout_panels()

        toolbar = QToolBar("Transport", self)
        toolbar.setMovable(False)
        self.addToolBar(toolbar)
        self._start_action = toolbar.addAction("Start", self._start)
        self._pause_action = toolbar.addAction("Pause", self.controller.pause)
        self._save_recording_action = toolbar.addAction("Save", self._save_recording)
        self._step_action = toolbar.addAction("Step", self.controller.step)
        self._reset_action = toolbar.addAction("Reset", self._reset)
        self._reset_action.setToolTip(
            "Restart with the active settings and pause at time zero."
        )
        toolbar.addSeparator()
        toolbar.addWidget(QLabel("Playback "))
        self._playback = QComboBox()
        self._playback.setToolTip(
            "Change playback pacing while keeping the physics step fixed."
        )
        for rate in PLAYBACK_RATES:
            self._playback.addItem(f"{rate:g}×", rate)

        self._playback.setCurrentIndex(PLAYBACK_RATES.index(1.0))
        self._playback.currentIndexChanged.connect(self._set_playback)
        toolbar.addWidget(self._playback)
        toolbar.addSeparator()
        toolbar.addWidget(QLabel("Display "))
        self._display_rate = QComboBox()
        self._display_rate.setToolTip("Target viewport refresh rate during playback.")
        for rate in DISPLAY_RATES:
            self._display_rate.addItem(f"{rate} fps", rate)

        self._display_rate.setCurrentIndex(len(DISPLAY_RATES) - 1)
        self._display_rate.currentIndexChanged.connect(self._set_display_rate)
        toolbar.addWidget(self._display_rate)
        toolbar.addSeparator()
        toolbar.addAction("Analysis", self._open_analysis)

        self.statusBar().addWidget(self._active_status)
        self.editor.changed.connect(self._apply_settings)
        self.editor.new_seed_requested.connect(self._new_seed)
        self.controller.updated.connect(self._refresh)
        self.viewport.rate_changed.connect(self._update_status)
        self._restore_preferences()
        self._fit_settings_panel(toolbar)
        self._set_recording_interval()
        self._restore_preset()
        self._refresh()

    def _open_analysis(self) -> None:
        """Open or activate the independent run analysis workspace."""
        if self._analysis_window is None:
            self._analysis_window = AnalysisWindow(self)

        self._analysis_window.show()
        self._analysis_window.raise_()
        self._analysis_window.activateWindow()

    def _build_recording_card(self) -> QGroupBox:
        """
        Build the recording card for the right-hand panel.

        :return: Card containing recording controls.
        """
        defaults = RecordingSettings()
        card = QGroupBox("Run Recording")
        layout = QFormLayout(card)
        self._sample_interval = QSpinBox()
        self._sample_interval.setRange(1, MAX_INTERVAL)
        self._sample_interval.setValue(defaults.interval)
        self._sample_interval.setKeyboardTracking(False)
        self._sample_interval.setSuffix(" steps")
        self._sample_interval.setToolTip("Simulation steps between snapshots.")
        layout.addRow("Recording Interval", self._sample_interval)

        self._record_next = QCheckBox("Record run")
        self._record_next.setChecked(defaults.enabled)
        self._record_next.setToolTip(
            "Record from step zero. Changes after the run begins apply on reset."
        )
        layout.addRow(self._record_next)

        self._record_next.toggled.connect(self._recording_settings_changed)
        self._sample_interval.valueChanged.connect(self._recording_settings_changed)
        return card

    def _build_monitoring_card(self) -> QGroupBox:
        """
        Create independent live measurement controls.

        :return: Card containing sampling and encounter settings.
        """
        card = QGroupBox("Live Monitoring")
        layout = QFormLayout(card)
        self._measurement_interval = QSpinBox()
        self._measurement_interval.setRange(1, MAX_INTERVAL)
        self._measurement_interval.setValue(DEFAULT_MEASUREMENT_INTERVAL)
        self._measurement_interval.setKeyboardTracking(False)
        self._measurement_interval.setSuffix(" steps")
        self._measurement_interval.setToolTip(
            "Simulation steps between live measurement samples."
        )
        layout.addRow("Measurement interval", self._measurement_interval)

        self._encounter_distance = QDoubleSpinBox()
        self._encounter_distance.setRange(
            0, NUMERIC_CONTROLS["width"].maximum + NUMERIC_CONTROLS["height"].maximum
        )
        self._encounter_distance.setDecimals(3)
        self._encounter_distance.setValue(DEFAULT_ENCOUNTER_DISTANCE)
        self._encounter_distance.setKeyboardTracking(False)
        self._encounter_distance.setSuffix(" BL")
        self._encounter_distance.setToolTip(
            "Count distinct fish pairs strictly closer than this distance."
        )
        layout.addRow("Encounter threshold", self._encounter_distance)

        self._measurement_interval.valueChanged.connect(self._set_measurement_options)
        self._encounter_distance.valueChanged.connect(self._set_measurement_options)
        return card

    def _set_measurement_options(self) -> None:
        """Apply the current live monitoring controls."""
        self.controller.set_measurement_options(
            self._measurement_interval.value(), self._encounter_distance.value()
        )

    def _recording_settings_changed(self) -> None:
        """Mark the preset as edited and apply the recording selection."""
        self._preset_modified = True
        self._set_recording_interval()

    def _recording_settings(self) -> RecordingSettings:
        """
        Read the recording options for the next run.

        :return: Current recording options.
        """
        return RecordingSettings(
            self._record_next.isChecked(),
            self._sample_interval.value(),
        )

    def _load_recording_settings(self, settings: RecordingSettings) -> None:
        """
        Apply preset recording options together.

        :param settings: Validated recording options.
        """
        with QSignalBlocker(self._record_next), QSignalBlocker(self._sample_interval):
            self._record_next.setChecked(settings.enabled)
            self._sample_interval.setValue(settings.interval)

        self._set_recording_interval()

    def _set_recording_interval(self) -> None:
        """Select the recording interval for the next run."""
        interval = (
            self._sample_interval.value() if self._record_next.isChecked() else None
        )
        self.controller.set_recording_interval(interval)

    def _save_recording(self) -> None:
        """Export the current recording atomically, keeping the buffer for retries."""
        recording = self.controller.recording
        if recording is None:
            return

        filename, _ = QFileDialog.getSaveFileName(
            self,
            "Save Run Recording",
            "shoalsim-recording.json",
            "JSON (*.json)",
            # The Qt filename field handles Command+V directly on macOS.
            options=(
                QFileDialog.Option.DontUseNativeDialog
                if sys.platform == "darwin"
                else QFileDialog.Option(0)
            ),
        )
        if not filename:
            return

        path = Path(filename)
        if not path.suffix:
            path = path.with_suffix(".json")
            if (
                path.exists()
                and QMessageBox.question(
                    self,
                    "Replace recording?",
                    f"Replace the existing file at {path}?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                != QMessageBox.StandardButton.Yes
            ):
                return

        try:
            recording.save(path)
        except (OSError, ValueError) as error:
            QMessageBox.warning(
                self, "Could not save run recording", f"{path}\n{error}"
            )
            return

        self.statusBar().showMessage(f"Saved run recording to {path}", 5000)

    def _layout_panels(self) -> None:
        """Place the simulation and its header to the left of the settings."""
        settings_layout = QVBoxLayout(self._settings_panel)
        settings_layout.addWidget(self.editor, 1)
        self._recording_card = self._build_recording_card()
        self.editor.add_card(self._recording_card)
        self._monitoring_card = self._build_monitoring_card()
        self.editor.add_card(self._monitoring_card)
        self._preset_controls = QWidget()
        settings_controls = QHBoxLayout(self._preset_controls)
        settings_controls.setContentsMargins(0, 0, 0, 0)
        load_settings = QPushButton("Load")
        load_settings.setToolTip("Load and apply simulation settings from JSON.")
        load_settings.setShortcut(QKeySequence(QKeySequence.StandardKey.Open))
        load_settings.clicked.connect(self._load_configuration)
        settings_controls.addWidget(load_settings)

        save_settings = QPushButton("Save")
        save_settings.setToolTip("Save the active simulation settings to JSON.")
        save_settings.setShortcut(QKeySequence(QKeySequence.StandardKey.Save))
        save_settings.clicked.connect(self._save_settings)
        settings_controls.addWidget(save_settings)

        defaults = QPushButton("Defaults")
        defaults.setToolTip("Restore the default simulation settings.")
        defaults.clicked.connect(self._restore_defaults)
        settings_controls.addWidget(defaults)
        settings_layout.addWidget(self._preset_controls)

        self._settings_panel.setMinimumWidth(265)

        display = QWidget()
        display_layout = QVBoxLayout(display)
        header = self._build_header()
        header_layout = header.layout()
        margins = header_layout.contentsMargins()
        gutter = margins.left()
        display_layout.setContentsMargins(gutter, 0, 0, gutter)
        header_layout.setContentsMargins(
            0, margins.top(), margins.right(), margins.bottom()
        )
        display_layout.addWidget(header)
        display_layout.addWidget(self.viewport, 1)
        display_layout.addWidget(self._monitor)
        self._main_splitter.addWidget(display)
        self._main_splitter.addWidget(self._settings_panel)
        self._main_splitter.setChildrenCollapsible(False)
        self._main_splitter.setStretchFactor(0, 1)
        self._main_splitter.setSizes([740, 650])
        self.setCentralWidget(self._main_splitter)

    def _fit_settings_panel(self, toolbar: QToolBar) -> None:
        """Make room for the settings columns when the screen can accommodate them.

        :param toolbar: Transport toolbar above the simulation and settings.
        """
        content = self.editor.widget()
        editor_frame = 2 * self.editor.frameWidth()
        margins = self._settings_panel.layout().contentsMargins()
        settings_width = content.minimumSizeHint().width() + editor_frame
        settings_width += margins.left() + margins.right()
        display_width = self._main_splitter.widget(0).minimumSizeHint().width()
        handle = self._main_splitter.handleWidth()
        available = self.screen().availableGeometry()
        minimum_width = display_width + settings_width + handle
        # Include the toolbars, preset buttons and layout margins in the height.
        settings_height = content.minimumSizeHint().height() + editor_frame
        settings_height += (
            margins.top()
            + margins.bottom()
            + self._settings_panel.layout().spacing()
            + self._preset_controls.sizeHint().height()
            + self.statusBar().sizeHint().height()
            + toolbar.sizeHint().height()
        )
        width = min(max(self.width(), minimum_width), available.width())
        height = min(max(self.height(), settings_height), available.height())
        self.resize(width, height)
        if minimum_width > available.width():
            return

        saved_width = self._main_splitter.sizes()[1]
        panel_width = min(
            max(saved_width, settings_width), width - display_width - handle
        )
        self._main_splitter.setSizes([width - panel_width - handle, panel_width])

    def _build_header(self) -> QWidget:
        """
        Create the application branding and active-run strapline.

        :return: Header widget for the simulation panel.
        """
        header = QWidget()
        row = QHBoxLayout(header)
        icon = QLabel()
        icon.setPixmap(self.windowIcon().pixmap(ICON_SIZE, ICON_SIZE))
        row.addWidget(icon)

        title = QLabel(f"ShoalSim {application_version()}")
        font = title.font()
        font.setBold(True)
        font.setPointSizeF(font.pointSizeF() * 1.45)
        title.setFont(font)
        labels = QVBoxLayout()
        labels.setSpacing(2)
        labels.addWidget(title)
        labels.addWidget(self._run_info)
        row.addLayout(labels, 1)
        return header

    def _restore_preferences(self) -> None:
        """Restore layout and playback preferences from Qt settings."""
        with (
            QSignalBlocker(self._measurement_interval),
            QSignalBlocker(self._encounter_distance),
        ):
            self._measurement_interval.setValue(
                self._preferences.value(
                    MEASUREMENT_INTERVAL_PREFERENCE,
                    DEFAULT_MEASUREMENT_INTERVAL,
                    type=int,
                )
            )
            self._encounter_distance.setValue(
                self._preferences.value(
                    ENCOUNTER_DISTANCE_PREFERENCE,
                    DEFAULT_ENCOUNTER_DISTANCE,
                    type=float,
                )
            )

        self._set_measurement_options()
        geometry = self._preferences.value("window_geometry")
        if isinstance(geometry, QByteArray):
            self.restoreGeometry(geometry)

        state = self._preferences.value(SPLITTER_PREFERENCE)
        if isinstance(state, QByteArray):
            self._main_splitter.restoreState(state)

        playback = self._preferences.value("playback", "1×", type=str)
        index = self._playback.findText(playback)
        if index >= 0:
            self._playback.setCurrentIndex(index)

        display_rate = self._preferences.value("display_rate", "60 fps", type=str)
        index = self._display_rate.findText(display_rate)
        if index >= 0:
            self._display_rate.setCurrentIndex(index)

    def _restore_preset(self) -> None:
        """Load the last active preset if its file is still accessible."""
        filename = self._preferences.value(PRESET_PREFERENCE, "", type=str)
        if not filename:
            return

        path = Path(filename)
        try:
            preset = Preset.load(path)
        except OSError, ValueError:
            self.statusBar().showMessage(f"Could not restore preset {path.stem}.", 5000)
            return

        self._use_preset(path, preset)

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        """
        Stop playback and save local interface preferences.

        :param event: Qt window close event.
        """
        self.controller.pause()
        self._preferences.setValue(
            MEASUREMENT_INTERVAL_PREFERENCE, self._measurement_interval.value()
        )
        self._preferences.setValue(
            ENCOUNTER_DISTANCE_PREFERENCE, self._encounter_distance.value()
        )
        self._preferences.setValue("window_geometry", self.saveGeometry())
        self._preferences.setValue(SPLITTER_PREFERENCE, self._main_splitter.saveState())
        self._preferences.setValue("playback", self._playback.currentText())
        self._preferences.setValue("display_rate", self._display_rate.currentText())
        if self._preset_path is None or self._preset_modified:
            self._preferences.remove(PRESET_PREFERENCE)
        else:
            self._preferences.setValue(PRESET_PREFERENCE, str(self._preset_path))

        super().closeEvent(event)

    def _set_playback(self) -> None:
        """Apply the selected playback multiplier immediately."""
        self.controller.set_playback(self._playback.currentData())

    def _set_display_rate(self) -> None:
        """Apply the viewport cadence immediately."""
        self.viewport.set_display_rate(self._display_rate.currentData())

    def _new_seed(self) -> None:
        """Apply a random seed distinct from the current seed in the editor."""
        limit = int(NUMERIC_CONTROLS["seed"].maximum)
        self.editor.set_seed((self.editor.seed + 1 + randbelow(limit)) % (limit + 1))

    def _restore_defaults(self) -> None:
        """Restore and apply the illustrative defaults."""
        if not self._apply_configuration(DEFAULTS):
            return

        self.controller.clear_measurements()
        self._preset_path = None
        self._load_recording_settings(RecordingSettings())
        with QSignalBlocker(self.editor):
            self.editor.load(DEFAULTS)

        self._update_run_info()

    def _apply_settings(self) -> None:
        """Start a fresh paused simulation when a valid setting changes."""
        try:
            config = self.editor.configuration()
        except ValueError as error:
            self.statusBar().showMessage(str(error))
            return

        if not self._apply_configuration(config):
            with QSignalBlocker(self.editor):
                self.editor.load(self.controller.simulation.config)

    def _apply_configuration(self, config: Configuration) -> bool:
        """
        Apply settings, asking before replacing an unsaved recording.

        :param config: Validated settings.
        :return: Whether the settings were accepted.
        """
        self.statusBar().clearMessage()
        if config == self.controller.simulation.config:
            return True

        if not self._confirm_recording_reset():
            return False

        self._preset_modified = True
        self.controller.reset(config)
        return True

    def _confirm_recording_reset(self) -> bool:
        """
        Ask before dropping samples that have yet to be exported.

        :return: Whether the run may be replaced.
        """
        recording = self.controller.recording
        if (
            self.controller.simulation.snapshot.step == 0
            or recording is None
            or not recording.unsaved
        ):
            return True

        return (
            QMessageBox.question(
                self,
                "Discard unsaved run recording?",
                "Starting a new run will discard the unsaved recording. Discard it?",
                QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            == QMessageBox.StandardButton.Discard
        )

    def _start(self) -> None:
        """Commit any focused input before disabling the settings panel."""
        focused = self.focusWidget()
        if focused is not None and self._settings_panel.isAncestorOf(focused):
            focused.clearFocus()

        self.controller.start()

    def _reset(self) -> None:
        """Replay the active settings from time zero, paused."""
        if self._confirm_recording_reset():
            self.controller.reset(self.controller.simulation.config)

    def _load_configuration(self) -> None:
        """Validate a selected JSON file before applying its settings."""
        filename, _ = QFileDialog.getOpenFileName(
            self, "Load settings", "", "JSON (*.json)"
        )
        if not filename:
            return

        try:
            preset = Preset.load(Path(filename))
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "Could not load configuration", str(error))
            return

        self._use_preset(Path(filename), preset)

    def _use_preset(self, path: Path, preset: Preset) -> None:
        """
        Apply validated settings and associate them with the preset file.

        :param path: Preset file that supplied the settings.
        :param preset: Validated model and recording settings.
        """
        if not self._apply_configuration(preset.config):
            return

        self.controller.clear_measurements()
        with QSignalBlocker(self.editor):
            self.editor.load(preset.config)

        self._load_recording_settings(preset.recording)
        self._preset_path = path.absolute()
        self._preset_modified = False
        self._update_run_info()

    def _save_settings(self) -> None:
        """Save the active simulation settings atomically."""
        config = self.controller.simulation.config
        suggested_path = str(self._preset_path or "shoalsim-settings.json")
        filename, _ = QFileDialog.getSaveFileName(
            self, "Save settings", suggested_path, "JSON (*.json)"
        )
        if not filename:
            return

        path = Path(filename)
        if not path.suffix:
            path = path.with_suffix(".json")

        try:
            Preset(config, self._recording_settings()).save(path)
        except OSError as error:
            QMessageBox.warning(self, "Could not save configuration", str(error))
            return

        self._preset_path = path.absolute()
        self._preset_modified = False
        self._update_run_info()

    def _refresh(self) -> None:
        """Publish the latest snapshot and update live run diagnostics."""
        simulation = self.controller.simulation
        config = simulation.config
        snapshot = simulation.snapshot
        running = self.controller.running
        self.viewport.display(config, snapshot, running)
        self._monitor.display(self.controller.measurements)
        self.editor.set_model_controls_enabled(not running)
        self._recording_card.setEnabled(not running)
        self._monitoring_card.setEnabled(not running)
        self._preset_controls.setEnabled(not running)
        self._start_action.setEnabled(not running)
        self._pause_action.setEnabled(running)
        self._step_action.setEnabled(not running)
        recording = self.controller.recording
        self._save_recording_action.setEnabled(recording is not None)
        save_tooltip = "Save the run recording"
        if recording is not None and recording.interrupted:
            save_tooltip += " (recording limit reached)"

        self._save_recording_action.setToolTip(save_tooltip)
        self._update_run_info()
        self._update_status()

    def _update_run_info(self) -> None:
        """Show the active preset name and simulation settings in the strapline."""
        config = self.controller.simulation.config
        preset = ""
        if self._preset_path is not None and not self._preset_modified:
            preset = f"{self._preset_path.stem} · "

        self._run_info.setText(
            f"{preset}Model v{MODEL_VERSION} · Seed {config.seed} · "
            f"{config.width:g} × {config.height:g} BL · "
            f"{config.boundary.value} boundary · "
            f"Fixed step {config.time_step:g} s"
        )

    def _update_status(self) -> None:
        """Display current transport, model clock and measured rendering rate."""
        simulation = self.controller.simulation
        config = simulation.config
        snapshot = simulation.snapshot
        fps = self.viewport.render_rate
        rate = "—" if fps is None else f"{fps:.1f} fps"
        state = "Running" if self.controller.running else "Paused"
        self._active_status.setText(
            f"{state}  |  t = {snapshot.step * config.time_step:.3f} s  |  "
            f"Step {snapshot.step}  |  {config.population} fish  |  Render {rate}"
        )


def main() -> int:
    """
    Launch ShoalSim.

    :return: Qt process exit status.
    """
    application = QApplication(sys.argv)
    application.setApplicationName("ShoalSim")
    application.setWindowIcon(_application_icon())
    window = MainWindow(QSettings("ShoalSim", "ShoalSim"))
    window.show()
    return application.exec()
