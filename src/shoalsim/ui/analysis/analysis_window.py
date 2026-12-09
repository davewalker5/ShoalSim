"""Independent desktop workspace for analysing one saved simulation run."""

from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from csv import writer
from dataclasses import replace
from io import StringIO
from pathlib import Path
from queue import SimpleQueue
from threading import Event
from typing import override

from PySide6.QtCore import (
    QAbstractTableModel,
    QIODevice,
    QModelIndex,
    QSaveFile,
    QSignalBlocker,
    Qt,
    QTimer,
)
from PySide6.QtGui import QCloseEvent, QKeySequence, QPalette, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QSpinBox,
    QTableView,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from shoalsim.analysis.analysis_tables import (
    SUMMARY_HEADERS,
    metadata_rows,
    settings_rows,
    summary_rows,
)
from shoalsim.analysis.chart_options import DEFAULT_CHART_COLUMNS
from shoalsim.analysis.group_dynamics import GroupObservation, measure_dynamics
from shoalsim.analysis.group_measurement import measure_groups
from shoalsim.analysis.measurement import DEFAULT_ENCOUNTER_DISTANCE
from shoalsim.analysis.rotational_events import (
    RotationalSettings,
    detect_rotational_order,
)
from shoalsim.analysis.run_analysis import (
    METRICS,
    SAMPLE_HEADERS,
    RunAnalysis,
    analyse,
    format_value,
)
from shoalsim.model.configuration import Configuration
from shoalsim.model.spatial import (
    DEFAULT_GROUP_DISTANCE,
    SpatialGroups,
    SpatialGroupSettings,
    identify_groups,
)
from shoalsim.model.state import Snapshot
from shoalsim.persistence.analysis_export import (
    DATASET_LABELS,
    ExportDataset,
    export_analysis,
)
from shoalsim.persistence.analysis_preset import (
    DEFAULT_TRAJECTORY_DURATION,
    MAX_DISTANCE,
    MAX_GRID_SIZE,
    AnalysisPreset,
)
from shoalsim.persistence.recording import MAX_SNAPSHOTS, RunRecording
from shoalsim.ui.analysis.analysis_chart import (
    CHART_EXPORT_SIZE,
    AnalysisChart,
    chart_export_palette,
    chart_line_colours,
)
from shoalsim.ui.analysis.chart_selection import ChartSelectionDialog
from shoalsim.ui.analysis.density_tab import DensityTab
from shoalsim.ui.analysis.group_behaviour_tab import GroupBehaviourTab
from shoalsim.ui.analysis.replay import ReplayController
from shoalsim.ui.analysis.replay_controls import ReplayControls
from shoalsim.ui.analysis.spatial_structure_tab import GroupsTab, PopulationTab
from shoalsim.ui.analysis.structural_timeline import StructuralTimeline
from shoalsim.ui.shared.viewport import Viewport


def _details_table(label: str) -> QTableWidget:
    """
    Build a read-only table for labeled recording details.

    :param label: Heading for the first column.
    :return: Empty table ready for a recording.
    """
    table = QTableWidget(0, 2)
    table.setHorizontalHeaderLabels((label, "Value"))
    table.setAlternatingRowColors(True)
    table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    table.verticalHeader().hide()
    table.horizontalHeader().setStretchLastSection(True)
    return table


def _distance_control(distance: float) -> QDoubleSpinBox:
    """
    Create an editor for an analytical distance in body lengths.

    :param distance: Initial distance in BL.
    :return: Editor that publishes a typed value when the edit is committed.
    """
    control = QDoubleSpinBox()
    control.setRange(0, MAX_DISTANCE)
    control.setDecimals(3)
    control.setSuffix(" BL")
    control.setValue(distance)
    control.setKeyboardTracking(False)
    return control


class _SampleTable(QAbstractTableModel):
    """Expose recorded rows on demand without allocating a widget per cell."""

    def __init__(self, parent: QWidget) -> None:
        """
        Initialise the empty sample model.

        :param parent: Owning widget.
        """
        super().__init__(parent)
        self._analysis: RunAnalysis | None = None

    def display(self, analysis: RunAnalysis) -> None:
        """
        Publish a new analytical dataset.

        :param analysis: Data to display.
        """
        self.beginResetModel()
        self._analysis = analysis
        self._spatial_groups = None
        self.endResetModel()

    @override
    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:
        """
        Return the number of recorded samples.

        :param parent: Qt model index for a possible parent row.
        :return: Root row count.
        """
        if parent.isValid() or self._analysis is None:
            return 0

        return len(self._analysis.times)

    @override
    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:
        """
        Return the number of step, time and metric columns.

        :param parent: Qt model index for a possible parent row.
        :return: Root column count.
        """
        return 0 if parent.isValid() else len(SAMPLE_HEADERS)

    @override
    def headerData(
        self, section: int, orientation: Qt.Orientation, role: int = Qt.DisplayRole
    ) -> str | None:
        """
        Identify a data column and its unit.

        :param section: Row or column index.
        :param orientation: Orientation of the header.
        :param role: Requested Qt data role.
        :return: Label for a horizontal display header.
        """
        if orientation == Qt.Orientation.Horizontal and role == Qt.DisplayRole:
            return SAMPLE_HEADERS[section]

        return None

    @override
    def data(self, index: QModelIndex, role: int = Qt.DisplayRole) -> str | None:
        """
        Read one displayed sample value.

        :param index: Requested table cell.
        :param role: Requested Qt data role.
        :return: Display text, or None for unsupported requests.
        """
        analysis = self._analysis
        if analysis is None or not index.isValid() or role != Qt.DisplayRole:
            return None

        row, column = index.row(), index.column()
        if column == 0:
            return str(analysis.recording.samples[row].step)

        if column == 1:
            return format_value(analysis.times[row])

        return format_value(analysis.values[row, column - 2])


class AnalysisWindow(QMainWindow):
    """Load, inspect and recalculate a recording independently of live playback."""

    def __init__(self, parent: QWidget | None = None) -> None:
        """
        Build the workspace without creating or consulting a simulation.

        :param parent: Optional window owner.
        """
        super().__init__(parent, Qt.WindowType.Window)
        # Application modality keeps the native title bar on macOS.
        self.setWindowModality(Qt.WindowModality.ApplicationModal)
        self.setWindowTitle("ShoalSim — Analysis")
        self.resize(1060, 675)
        self._close_shortcut = QShortcut(QKeySequence.StandardKey.Close, self)
        self._close_shortcut.activated.connect(self.close)
        self._analysis: RunAnalysis | None = None

        # Analysis runs in the background. The GUI checks for progress and
        # results on its own timer so the window stays responsive.
        self._job: Future[RunAnalysis] | None = None
        self._export_job: Future[None] | None = None
        self._cancelled = Event()
        self._restart_analysis = False
        self._progress_updates: SimpleQueue[int] = SimpleQueue()
        self._poller = QTimer(self)
        self._poller.setInterval(50)
        self._poller.timeout.connect(self._poll)

        self._file_dialog = QFileDialog(self)
        self._file_dialog.setOption(QFileDialog.Option.DontUseNativeDialog)
        self._file_dialog.setWindowTitle("Open run recording")
        self._file_dialog.setFileMode(QFileDialog.FileMode.ExistingFile)
        self._file_dialog.setNameFilter("Run recordings (*.json);;All files (*)")
        self._file_dialog.fileSelected.connect(self._load)

        self._export_dialog = QFileDialog(self)
        self._export_dialog.setOption(QFileDialog.Option.DontUseNativeDialog)
        self._export_dialog.setWindowTitle("Export analytical data")
        self._export_dialog.setAcceptMode(QFileDialog.AcceptMode.AcceptSave)
        self._export_dialog.setNameFilter("Excel workbook (*.xlsx)")
        self._export_dialog.setDefaultSuffix("xlsx")
        self._export_dialog.fileSelected.connect(self._export)
        self._export_options = QDialog(self)
        self._export_options.setWindowTitle("Select export datasets")
        options_layout = QVBoxLayout(self._export_options)
        self._export_datasets = {
            dataset: QCheckBox(label) for dataset, label in DATASET_LABELS
        }
        self._export_options_buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        for checkbox in self._export_datasets.values():
            options_layout.addWidget(checkbox)
            checkbox.toggled.connect(self._update_export_selection)

        options_layout.addWidget(self._export_options_buttons)
        self._export_options_buttons.accepted.connect(self._export_options.accept)
        self._export_options_buttons.rejected.connect(self._export_options.reject)
        self._export_options.accepted.connect(self._choose_export_destination)

        self._threshold = _distance_control(DEFAULT_ENCOUNTER_DISTANCE)
        self._threshold.valueChanged.connect(self._recalculate)
        self._group_distance = _distance_control(DEFAULT_GROUP_DISTANCE)
        self._group_distance.valueChanged.connect(self._apply_group_distance)
        self._original_distances = (
            self._threshold.value(),
            self._group_distance.value(),
        )
        self._density_tab = DensityTab()
        self._density_export_button = QPushButton("Export Charts")
        self._density_export_button.clicked.connect(self._export_density_charts)
        self._density_columns = QSpinBox()
        self._density_rows = QSpinBox()
        self._density_start = QSpinBox()
        self._density_end = QSpinBox()
        for control in (self._density_columns, self._density_rows):
            control.setRange(1, MAX_GRID_SIZE)

        self._density_start.valueChanged.connect(self._density_end.setMinimum)
        self._density_end.valueChanged.connect(self._density_start.setMaximum)
        self._trajectory_duration = DEFAULT_TRAJECTORY_DURATION
        self._trajectory_duration_control = QDoubleSpinBox()
        self._trajectory_duration_control.setRange(0.01, 60.0)
        self._trajectory_duration_control.setSuffix(" s")
        self._trajectory_duration_control.setSingleStep(0.5)
        self._trajectory_duration_control.setKeyboardTracking(False)
        self._rotation_settings = RotationalSettings()
        self._rotation_controls = tuple(QLineEdit() for _ in range(4))
        self._settings_dialog = self._build_settings_dialog()

        self._status = QLabel("Open a recording to begin analysis.")
        self._status.setWordWrap(True)
        self._status.setTextFormat(Qt.TextFormat.PlainText)
        self._progress = QProgressBar()
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        self._cancel = QPushButton("Cancel")
        self._cancel.clicked.connect(self._cancel_job)
        self._cancel.setEnabled(False)

        self._replay = ReplayController(self)
        self._view_export_button = QPushButton("Export View")
        self._view_export_button.clicked.connect(self._export_replay_view)
        self._replay_view = Viewport(None, None)
        self._replay_zoom = QSlider(Qt.Orientation.Horizontal)
        self._replay_zoom.setRange(100, 400)
        self._replay_zoom.setValue(100)
        self._replay_zoom.setSingleStep(10)
        self._replay_zoom.setPageStep(50)
        self._replay_zoom.setAccessibleName("Zoom")
        self._replay_zoom.setToolTip("Zoom the replay viewport. Drag the view to pan.")
        self._replay_zoom.valueChanged.connect(self._change_replay_zoom)
        self._group_chart_export_button = QPushButton("Export Chart and CSV")
        self._group_chart_export_button.clicked.connect(self._export_group_chart)
        self._timeline = StructuralTimeline()
        self._timeline.time_selected.connect(self._replay.seek_time)
        self._replay_tab = self._build_replay_tab()
        self._groups_tab = GroupsTab()
        self._population_tab = PopulationTab()
        self._group_behaviour_tab = GroupBehaviourTab()
        self._group_sample: Snapshot | None = None
        self._spatial_groups: SpatialGroups | None = None
        self._chart = AnalysisChart()
        self._chart.time_selected.connect(self._replay.seek_time)
        self._replay_readings = QLabel()
        self._replay_readings.setWordWrap(True)
        self._chart_columns = DEFAULT_CHART_COLUMNS
        self._chart_selection = ChartSelectionDialog(self)
        self._chart_selection.accepted.connect(self._apply_chart_selection)
        self._select_charts = QPushButton("Select Charts")
        self._select_charts.clicked.connect(self._open_chart_selection)
        self._reset_zoom = QPushButton("Reset View")
        self._reset_zoom.clicked.connect(self._chart.reset_range)
        self._chart_export_button = QPushButton("Export Chart")
        self._chart_export_button.clicked.connect(self._choose_chart_destination)
        self._replay_controls = ReplayControls(
            self._replay,
            self._view_export_button,
            zoom_slider=self._replay_zoom,
            group_behaviour_actions=(self._group_chart_export_button,),
            density_action=self._density_export_button,
            chart_actions=(
                self._select_charts,
                self._reset_zoom,
                self._chart_export_button,
            ),
        )
        self._summary = QTableWidget(len(METRICS), len(SUMMARY_HEADERS))
        self._settings = _details_table("Setting")
        self._metadata = _details_table("Field")
        self._samples = _SampleTable(self)
        self._tabs = QTabWidget()
        self._tabs.setEnabled(False)
        self._build_layout()
        self._replay.changed.connect(self._sync_replay)
        self._tabs.currentChanged.connect(self._sync_sample_tab)
        self._tabs.currentChanged.connect(self._update_replay_actions)
        self._update_replay_actions()

    def _update_replay_actions(self) -> None:
        """Show the transport-row actions for the selected analysis tab."""
        tab = self._tabs.currentWidget()
        self._replay_controls.set_view_actions_visible(tab is self._replay_tab)
        self._group_chart_export_button.setVisible(tab is self._group_behaviour_tab)
        self._density_export_button.setVisible(tab is self._density_tab)
        self._replay_controls.set_chart_actions_visible(tab is self._time_series_tab)

    def _change_replay_zoom(self, percent: int) -> None:
        """Apply the selected viewport magnification."""
        self._replay_view.set_zoom(percent / 100)

    def _build_layout(self) -> None:
        """Arrange the analysis toolbar, tabs and replay controls."""
        toolbar = QToolBar("Analysis", self)
        toolbar.setMovable(False)
        self.addToolBar(toolbar)
        self._open_action = toolbar.addAction("Open Recording", self._file_dialog.open)
        self._export_action = toolbar.addAction(
            "Export Analysis", self._choose_export_datasets
        )
        self._export_action.setEnabled(False)
        toolbar.addSeparator()
        self._settings_action = toolbar.addAction(
            "Analysis Settings", self._open_settings
        )

        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setSpacing(4)

        # The tabs show behavioural patterns, individual observations, run
        # statistics and the settings and metadata needed to interpret them.
        tabs = self._tabs
        self._time_series_tab = self._chart_tab()
        tabs.addTab(self._time_series_tab, "Charts")

        samples = QTableView()
        samples.setModel(self._samples)
        samples.setAlternatingRowColors(True)
        samples.verticalHeader().hide()
        header = samples.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        header.setStretchLastSection(True)
        for column, heading in enumerate(SAMPLE_HEADERS):
            samples.setColumnWidth(
                column, header.fontMetrics().horizontalAdvance(heading) + 24
            )

        tabs.addTab(samples, "Samples")
        tabs.addTab(self._replay_tab, "Replay")
        tabs.addTab(self._density_tab, "Density")
        tabs.addTab(self._groups_tab, "Groups")
        tabs.addTab(self._population_tab, "Population")
        tabs.addTab(self._group_behaviour_tab, "Group Behaviour")
        tabs.addTab(self._timeline, "Event Timeline")
        tabs.addTab(self._summary_tab(), "Summary")
        tabs.addTab(self._settings, "Settings")
        tabs.addTab(self._metadata, "Metadata")
        layout.addWidget(tabs, 1)
        layout.addWidget(self._replay_controls)

        # Keep progress and status visible so starting or finishing analysis
        # leaves the tab area at the same size.
        activity = QHBoxLayout()
        activity.addWidget(self._status, 1)
        activity.addWidget(self._progress)
        activity.addWidget(self._cancel)
        layout.addLayout(activity)
        self.setCentralWidget(central)

    def _build_replay_tab(self) -> QWidget:
        """Place replay overlay controls beside the viewport."""
        tab = QWidget()
        layout = QHBoxLayout(tab)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        controls = QWidget()
        controls.setAutoFillBackground(True)
        options = QVBoxLayout(controls)
        options.setContentsMargins(12, 12, 12, 12)
        for label, set_visible, checked in (
            (
                "Show group boundaries",
                self._replay_view.set_group_boundaries_visible,
                True,
            ),
            (
                "Show group identifiers",
                self._replay_view.set_group_identifiers_visible,
                True,
            ),
            (
                "Show group centres and directions",
                self._replay_view.set_group_centres_visible,
                False,
            ),
            (
                "Show neighbour connectivity",
                self._replay_view.set_neighbour_connectivity_visible,
                False,
            ),
        ):
            checkbox = QCheckBox(label)
            checkbox.setChecked(checked)
            checkbox.toggled.connect(set_visible)
            options.addWidget(checkbox, alignment=Qt.AlignmentFlag.AlignLeft)

        self._show_trajectories = QCheckBox("Show trajectories")
        self._show_trajectories.toggled.connect(self._sync_sample_tab)
        options.addWidget(self._show_trajectories, alignment=Qt.AlignmentFlag.AlignLeft)
        options.addStretch()
        layout.addWidget(controls)
        layout.addWidget(self._replay_view, 1)
        return tab

    def _build_settings_dialog(self) -> QDialog:
        """Build the settings dialog with controls grouped by analysis area."""
        dialog = QDialog(self)
        dialog.setWindowTitle("Analysis Settings")
        layout = QVBoxLayout(dialog)

        encounters = QGroupBox("Population behaviour")
        QFormLayout(encounters).addRow("Encounter threshold", self._threshold)
        layout.addWidget(encounters)

        groups = QGroupBox("Spatial groups")
        QFormLayout(groups).addRow("Group distance", self._group_distance)
        layout.addWidget(groups)

        replay = QGroupBox("Replay")
        QFormLayout(replay).addRow(
            "Trajectory duration", self._trajectory_duration_control
        )
        layout.addWidget(replay)

        rotation = QGroupBox("Rotational Order Detection")
        rotation_form = QFormLayout(rotation)
        labels = (
            "Establishment threshold",
            "Loss threshold",
            "Establishment persistence (s)",
            "Loss persistence (s)",
        )
        for label, control in zip(labels, self._rotation_controls, strict=True):
            rotation_form.addRow(label, control)

        layout.addWidget(rotation)
        self._density_settings_group = QGroupBox("Density maps")
        density = QFormLayout(self._density_settings_group)
        for label, control in (
            ("Grid columns", self._density_columns),
            ("Grid rows", self._density_rows),
            ("Start sample", self._density_start),
            ("End sample", self._density_end),
        ):
            control.setKeyboardTracking(False)
            density.addRow(label, control)

        layout.addWidget(self._density_settings_group)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        load = buttons.addButton("Load", QDialogButtonBox.ButtonRole.ActionRole)
        save = buttons.addButton("Save", QDialogButtonBox.ButtonRole.ActionRole)
        reset = buttons.addButton(QDialogButtonBox.StandardButton.Reset)
        load.clicked.connect(self._load_analysis_preset)
        save.clicked.connect(self._save_analysis_preset)
        reset.clicked.connect(lambda: self._set_preset_controls(AnalysisPreset()))
        buttons.accepted.connect(self._accept_analysis_settings)
        buttons.rejected.connect(dialog.reject)
        dialog.rejected.connect(self._restore_settings)
        dialog.accepted.connect(self._apply_density_settings)
        dialog.accepted.connect(self._apply_trajectory_settings)
        layout.addWidget(buttons)
        return dialog

    def _read_rotation_settings(self) -> RotationalSettings:
        """Validate the detection criteria currently entered in the dialog.

        :return: Validated rotational settings.
        :raises ValueError: A field is not numeric or the criteria are invalid.
        """
        try:
            values = [float(control.text()) for control in self._rotation_controls]
        except ValueError as error:
            raise ValueError(
                "Enter a number in each rotational order field."
            ) from error

        return RotationalSettings(*values)

    def _accept_analysis_settings(self) -> None:
        """Apply valid detection criteria and accept the analysis settings dialog."""
        try:
            settings = self._read_rotation_settings()
        except ValueError as error:
            QMessageBox.warning(
                self._settings_dialog, "Rotational Order Detection", str(error)
            )
            return

        self._rotation_settings = settings
        if self._analysis is not None and self._analysis.rotation.settings != settings:
            analysis = self._with_rotation_settings(self._analysis)
            self._analysis = analysis
            self._display_metadata(analysis)
            self._timeline.display(analysis)

        self._settings_dialog.accept()

    def _with_rotation_settings(self, analysis: RunAnalysis) -> RunAnalysis:
        """Refresh behavioural evidence from cached group measurements if necessary.

        :param analysis: Completed analysis for the current recording.
        :return: Analysis with the currently applied rotational criteria.
        """
        if analysis.rotation.settings == self._rotation_settings:
            return analysis

        return replace(
            analysis,
            rotation=detect_rotational_order(
                analysis.rotation_samples,
                analysis.structural_events,
                self._rotation_settings,
            ),
        )

    def _open_settings(self) -> None:
        """Remember the applied settings before opening the live editors."""
        self._original_distances = (
            self._threshold.value(),
            self._group_distance.value(),
        )
        self._set_preset_controls(
            AnalysisPreset(
                *self._original_distances,
                self._trajectory_duration,
                *self._density_tab.settings,
                rotational_order=self._rotation_settings,
            )
        )
        self._settings_dialog.open()

    def _set_preset_controls(self, preset: AnalysisPreset) -> None:
        """Populate the dialog and refresh changed distance previews once."""
        old_distances = (self._threshold.value(), self._group_distance.value())
        with QSignalBlocker(self._threshold), QSignalBlocker(self._group_distance):
            self._threshold.setValue(preset.encounter_distance)
            self._group_distance.setValue(preset.group_distance)

        rotation = preset.rotational_order
        values = (
            rotation.establishment_threshold,
            rotation.loss_threshold,
            rotation.establishment_persistence,
            rotation.loss_persistence,
        )
        for control, value in zip(self._rotation_controls, values, strict=True):
            control.setText(str(value))

        self._trajectory_duration_control.setValue(preset.trajectory_duration)
        self._density_columns.setValue(preset.grid_columns)
        self._density_rows.setValue(preset.grid_rows)
        count = (
            len(self._analysis.recording.samples) if self._analysis else MAX_SNAPSHOTS
        )
        start, end = min(preset.start_sample, count), min(preset.end_sample, count)
        with QSignalBlocker(self._density_start), QSignalBlocker(self._density_end):
            self._density_start.setRange(1, end)
            self._density_end.setRange(start, count)
            self._density_start.setValue(start)
            self._density_end.setValue(end)

        if old_distances != (self._threshold.value(), self._group_distance.value()):
            self._apply_group_distance()

    def _load_analysis_preset(self) -> None:
        """Choose a JSON preset and apply it to the dialog after validation."""
        parent = self._settings_dialog
        filename, _ = QFileDialog.getOpenFileName(
            parent,
            "Load Analysis Preset",
            "",
            "JSON files (*.json)",
            options=QFileDialog.Option.DontUseNativeDialog,
        )
        if filename:
            try:
                preset = AnalysisPreset.load(Path(filename))
            except (OSError, ValueError) as error:
                QMessageBox.critical(parent, "Load Analysis Preset", str(error))
            else:
                self._set_preset_controls(preset)

        self._restore_settings_focus()

    def _save_analysis_preset(self) -> None:
        """Save the values currently displayed in the settings dialog."""
        parent = self._settings_dialog
        try:
            rotation = self._read_rotation_settings()
        except ValueError as error:
            QMessageBox.warning(parent, "Rotational Order Detection", str(error))
            return

        filename, _ = QFileDialog.getSaveFileName(
            parent,
            "Save Analysis Preset",
            "analysis-preset.json",
            "JSON files (*.json)",
            options=QFileDialog.Option.DontUseNativeDialog,
        )
        if not filename:
            self._restore_settings_focus()
            return

        path = Path(filename)
        if not path.suffix:
            path = path.with_suffix(".json")

        preset = AnalysisPreset(
            self._threshold.value(),
            self._group_distance.value(),
            self._trajectory_duration_control.value(),
            self._density_columns.value(),
            self._density_rows.value(),
            self._density_start.value(),
            self._density_end.value(),
            rotational_order=rotation,
        )
        try:
            preset.save(path)
        except OSError as error:
            QMessageBox.critical(parent, "Save Analysis Preset", str(error))

        self._restore_settings_focus()

    def _restore_settings_focus(self) -> None:
        """Restore the settings window after the native picker has closed."""
        QTimer.singleShot(0, self, self._activate_settings_dialog)

    def _activate_settings_dialog(self) -> None:
        """Raise the Analysis window and give its open Settings dialog focus."""
        dialog = self._settings_dialog
        if self.isVisible() and dialog.isVisible():
            self.raise_()
            dialog.raise_()
            dialog.activateWindow()

    def _apply_density_settings(self) -> None:
        """Commit the density controls when the settings dialog is accepted."""
        self._density_tab.set_settings(
            self._density_columns.value(),
            self._density_rows.value(),
            self._density_start.value(),
            self._density_end.value(),
        )

    def _apply_trajectory_settings(self) -> None:
        """Commit the new lookback duration and refresh the current replay view."""
        duration = self._trajectory_duration_control.value()
        if duration != self._trajectory_duration:
            self._trajectory_duration = duration
            if self._show_trajectories.isChecked():
                self._sync_sample_tab()

    def _restore_settings(self) -> None:
        """Reapply the settings from before the dialog was opened."""
        encounter_distance, group_distance = self._original_distances
        if (self._threshold.value(), self._group_distance.value()) == (
            encounter_distance,
            group_distance,
        ):
            return

        with QSignalBlocker(self._threshold), QSignalBlocker(self._group_distance):
            self._threshold.setValue(encounter_distance)
            self._group_distance.setValue(group_distance)

        self._apply_group_distance()

    def _open_chart_selection(self) -> None:
        """Open the dialog with the chart currently shown already checked."""
        self._chart_selection.open_for(self._chart_columns)

    def _apply_chart_selection(self) -> None:
        """Plot the accepted selection and update its current replay readings."""
        self._chart_columns = self._chart_selection.selected_columns
        if self._analysis is not None:
            self._chart.display(self._analysis, self._chart_columns)
            self._sync_replay_chart()

    def _chart_tab(self) -> QWidget:
        """
        Display the plot and its current sample readings.

        :return: Time-series tab.
        """
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.addWidget(self._chart, 1)
        layout.addWidget(self._replay_readings)
        instructions = QLabel(
            "Click to seek · Scroll to zoom · Drag to pan · Hover to inspect a sample"
        )
        layout.addWidget(instructions)
        return tab

    def _choose_chart_destination(self) -> None:
        """Capture the displayed chart and prompt for its PNG destination."""
        if self._analysis is None:
            return

        source = self._analysis.source

        self._choose_view_png(
            self._chart.capture_chart(),
            source.with_name(f"{source.stem}-chart.png"),
            "Export Chart",
        )

    def _export_replay_view(self) -> None:
        """Capture the visible replay frame and prompt for its PNG destination."""
        analysis, sample = self._analysis, self._replay.sample
        index = self._replay.index
        if analysis is None or sample is None or index is None:
            return

        theme = self._replay_view.palette()
        palette = chart_export_palette(theme)
        border, _ = chart_line_colours(theme)
        palette.setColor(QPalette.ColorRole.Midlight, border)
        caption = (
            f"Time {format_value(self._replay.time)} s"
            f" · Sample {index + 1:,} of {self._replay.count:,} · Step {sample.step:,}"
        )
        self._choose_view_png(
            self._replay_view.capture_frame(CHART_EXPORT_SIZE, palette, caption),
            analysis.source.with_name(f"{analysis.source.stem}-step-{sample.step}.png"),
            "Export View",
        )

    def _export_density_charts(self) -> None:
        """Capture both density maps and prompt for a PNG destination."""
        if self._analysis is None:
            return

        source = self._analysis.source
        self._choose_view_png(
            self._density_tab.capture_charts(),
            source.with_name(f"{source.stem}-density.png"),
            "Export charts",
        )

    def _export_group_chart(self) -> None:
        """Capture the current sample's scatter plot and group details."""
        analysis, sample = self._analysis, self._replay.sample
        if analysis is None or sample is None:
            return

        source = analysis.source
        details = StringIO(newline="")
        writer(details).writerows(self._group_behaviour_tab.group_details())
        self._choose_view_png(
            self._group_behaviour_tab.capture_chart(),
            source.with_name(f"{source.stem}-group-behaviour-step-{sample.step}.png"),
            "Export Chart and CSV",
            details.getvalue().encode("utf-8"),
        )

    def _choose_view_png(
        self,
        image: QPixmap,
        suggested_path: Path,
        title: str,
        csv_data: bytes | None = None,
    ) -> None:
        """
        Prompt for the destination of a captured analysis view.

        :param image: View captured at click time, before playback can advance.
        :param suggested_path: Initial save directory and PNG filename.
        :param title: Export dialog title.
        :param csv_data: Optional contents for the companion CSV.
        """
        dialog = QFileDialog(self)
        # A Qt-owned picker stays in Analysis's modal window stack.
        dialog.setOption(QFileDialog.Option.DontUseNativeDialog)
        dialog.setWindowTitle(title)
        dialog.setDirectory(str(suggested_path.parent))
        dialog.setNameFilter("PNG image (*.png)")
        dialog.setAcceptMode(QFileDialog.AcceptMode.AcceptSave)
        dialog.setDefaultSuffix("png")
        dialog.selectFile(suggested_path.name)
        dialog.fileSelected.connect(
            lambda filename: self._save_view_png(image, filename, title, csv_data)
        )
        dialog.finished.connect(dialog.deleteLater)
        dialog.finished.connect(self._restore_analysis_focus)
        dialog.open()

    def _restore_analysis_focus(self) -> None:
        """Return focus after the native save dialog finishes closing."""
        QTimer.singleShot(0, self, self._activate_analysis_window)

    def _activate_analysis_window(self) -> None:
        """Bring the Analysis window forward if it is still visible."""
        if self.isVisible():
            self.raise_()
            self.activateWindow()

    def _save_view_png(
        self, image: QPixmap, filename: str, title: str, csv_data: bytes | None = None
    ) -> None:
        """Write the captured view and stage any companion CSV before committing.

        :param image: Rendered view at the captured sample.
        :param filename: PNG path selected in the save dialog.
        :param title: Export action shown in prompts and errors.
        :param csv_data: Optional group readings captured with the image.
        """
        mode = QIODevice.OpenModeFlag.WriteOnly
        companion = None
        if csv_data is not None:
            csv_path = Path(filename).with_suffix(".csv")
            if Path(filename).suffix.lower() != ".png":
                QMessageBox.critical(
                    self, title, "Choose a PNG filename for the chart."
                )
                return

            if (
                csv_path.exists()
                and QMessageBox.question(
                    self,
                    title,
                    f"Replace the existing CSV at {csv_path}?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                != QMessageBox.StandardButton.Yes
            ):
                return

            companion = QSaveFile(str(csv_path))
            if not companion.open(mode) or companion.write(csv_data) != len(csv_data):
                QMessageBox.critical(
                    self, title, f"Could not write the CSV to {csv_path}."
                )
                return

        destination = QSaveFile(filename)
        if not (
            destination.open(mode)
            and image.save(destination, "PNG")
            and destination.commit()
        ):
            QMessageBox.critical(self, title, f"Could not save the PNG to {filename}.")
            return

        if companion is not None and not companion.commit():
            QMessageBox.critical(
                self,
                title,
                f"The PNG was saved. Could not save the CSV to {companion.fileName()}.",
            )

    def _summary_tab(self) -> QWidget:
        """
        Add the descriptive statistics with their calculation convention.

        :return: Summary statistics tab.
        """
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self._summary.setHorizontalHeaderLabels(SUMMARY_HEADERS)
        self._summary.verticalHeader().hide()
        self._summary.setAlternatingRowColors(True)
        self._summary.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        header = self._summary.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setStretchLastSection(True)
        layout.addWidget(self._summary)
        convention = QLabel(
            "Statistics use valid recorded samples from this run. "
            "SD is population standard deviation (divisor N). "
            "Unavailable values are counted separately and excluded from calculations."
        )
        convention.setWordWrap(True)
        layout.addWidget(convention)
        return tab

    def _load(self, filename: str) -> None:
        """
        Analyse a newly selected recording.

        :param filename: Path selected in the file dialog.
        """
        self._start_job(Path(filename), None)

    def _choose_export_datasets(self) -> None:
        """Offer all analytical datasets when starting a workbook export."""
        for dataset, checkbox in self._export_datasets.items():
            checkbox.setChecked(True)

        self._export_options.open()

    def _update_export_selection(self) -> None:
        """Require an analytical dataset before choosing a workbook destination."""
        proceed = self._export_options_buttons.button(
            QDialogButtonBox.StandardButton.Ok
        )
        proceed.setEnabled(
            any(checkbox.isChecked() for checkbox in self._export_datasets.values())
        )

    def _choose_export_destination(self) -> None:
        """Suggest a workbook name based on the recording being analysed."""
        if self._analysis is None:
            return

        source = self._analysis.source
        self._export_dialog.setDirectory(str(source.parent))
        self._export_dialog.selectFile(f"{source.stem}-analysis.xlsx")
        self._export_dialog.open()

    def _export(self, filename: str) -> None:
        """
        Save the displayed dataset while keeping the analysis window responsive.

        :param filename: Workbook path selected in the save dialog.
        """
        if (
            self._analysis is None
            or self._job is not None
            or self._export_job is not None
        ):
            return

        # Keep the displayed recording and threshold tied to the dataset
        # being exported until the workbook has been written.
        self._open_action.setEnabled(False)
        self._settings_action.setEnabled(False)
        self._export_action.setEnabled(False)
        self._progress.setRange(0, 0)
        self._status.setText("Exporting analytical data…")
        datasets = ExportDataset(0)
        for dataset, checkbox in self._export_datasets.items():
            if checkbox.isChecked():
                datasets |= dataset

        group_settings = SpatialGroupSettings(self._group_distance.value())
        executor = ThreadPoolExecutor(max_workers=1)
        self._export_job = executor.submit(
            export_analysis, self._analysis, Path(filename), datasets, group_settings
        )
        executor.shutdown(wait=False)
        self._poller.start()

    def _poll_export(self, job: Future[None]) -> None:
        """
        Show the export outcome and allow the same dataset to be exported again.

        :param job: Background workbook write.
        """
        if not job.done():
            return

        self._export_job = None
        self._poller.stop()
        self._open_action.setEnabled(True)
        self._settings_action.setEnabled(True)
        self._export_action.setEnabled(True)
        self._progress.setRange(0, 100)
        try:
            job.result()
        except (OSError, ValueError) as error:
            self._progress.setValue(0)
            self._status.setText(f"Could not export analytical data. {error}")
        else:
            self._progress.setValue(100)
            self._status.setText("Analytical data exported.")

    def _apply_group_distance(self) -> None:
        """Preview spatial connectivity and refresh the group chart readings."""
        self._sync_sample_tab()
        self._recalculate()

    def _recalculate(self) -> None:
        """Apply the edited distances to the currently loaded recording."""
        if self._analysis is None:
            return

        if self._job is not None:
            # A newer threshold supersedes work still running for an older
            # one. Wait for that worker to exit before analysing again.
            self._restart_analysis = True
            self._cancelled.set()
            return

        self._start_job(self._analysis.source, self._analysis.recording)

    def _start_job(self, source: Path, recording: RunRecording | None) -> None:
        """
        Run file loading and numerical work outside the GUI thread.

        :param source: Original recording path.
        :param recording: In-memory recording for recalculation, if available.
        """
        if self._job is not None or self._export_job is not None:
            return

        if recording is None:
            self._replay.pause()

        self._cancelled = Event()
        self._progress_updates = SimpleQueue()
        self._open_action.setEnabled(False)
        self._settings_action.setEnabled(False)
        self._export_action.setEnabled(False)
        self._cancel.setEnabled(True)
        self._progress.setRange(0, 0)
        self._status.setText(
            "Loading recording…" if recording is None else "Analysing recorded samples…"
        )
        executor = ThreadPoolExecutor(max_workers=1)
        self._job = executor.submit(
            analyse,
            source,
            recording,
            self._threshold.value(),
            self._cancelled,
            self._progress_updates.put,
            group_settings=SpatialGroupSettings(self._group_distance.value()),
            rotation_settings=self._rotation_settings,
        )
        executor.shutdown(wait=False)
        self._poller.start()

    def _cancel_job(self) -> None:
        """Request cancellation without disturbing the last published result."""
        self._restart_analysis = False
        self._cancelled.set()
        self._cancel.setEnabled(False)
        self._status.setText("Cancelling analysis…")

    def _poll(self) -> None:
        """Update the status of the active analysis or export."""
        if self._export_job is not None:
            self._poll_export(self._export_job)
            return

        while not self._progress_updates.empty():
            percent = self._progress_updates.get_nowait()
            if not self._cancelled.is_set():
                self._progress.setRange(0, 100)
                self._progress.setValue(percent)
                self._status.setText("Analysing recorded samples…")

        if self._job is None or not self._job.done():
            return

        job, self._job = self._job, None
        if self._restart_analysis:
            self._restart_analysis = False
            self._recalculate()
            return

        self._poller.stop()
        self._progress.setRange(0, 100)
        self._cancel.setEnabled(False)
        self._open_action.setEnabled(True)
        self._settings_action.setEnabled(True)
        try:
            result = job.result()
            if self._cancelled.is_set():
                raise CancelledError()
        except CancelledError:
            self._status.setText("Analysis cancelled.")
        except (OSError, ValueError, OverflowError, RecursionError) as error:
            self._status.setText(f"Could not analyse recording. {error}")
        else:
            self._display(result)
            self._progress.setValue(100)
            self._status.setText("Analysis complete.")
            return

        self._progress.setValue(0)
        self._export_action.setEnabled(self._analysis is not None)
        if self._analysis is not None:
            with QSignalBlocker(self._threshold), QSignalBlocker(self._group_distance):
                self._threshold.setValue(self._analysis.encounter_distance)
                if self._analysis.group_settings is not None:
                    self._group_distance.setValue(
                        self._analysis.group_settings.group_distance
                    )

            self._sync_sample_tab()

    def _display(self, analysis: RunAnalysis) -> None:
        """
        Refresh all analytical views with one completed result.

        :param analysis: Successful recording analysis.
        """
        analysis = self._with_rotation_settings(analysis)
        self._analysis = analysis
        self._spatial_groups = None
        self._display_metadata(analysis)
        self._display_settings(analysis.recording.config)
        self._samples.display(analysis)
        for row, cells in enumerate(summary_rows(analysis)):
            for column, value in enumerate(cells):
                reading = value if isinstance(value, str) else format_value(value)
                self._summary.setItem(row, column, QTableWidgetItem(reading))

        self._timeline.display(analysis)
        self._density_tab.set_recording(analysis.recording)
        self._chart.display(analysis, self._chart_columns)
        if self._replay.recording is not analysis.recording:
            self._replay.load(analysis.recording)
        else:
            self._sync_replay()

        self._tabs.setEnabled(True)
        self._export_action.setEnabled(True)

    def _sync_replay(self) -> None:
        """Publish the same recorded sample to the chart and replay viewport."""
        self._sync_replay_chart()
        self._sync_sample_tab()

    def _sync_replay_chart(self) -> None:
        """Update the marker and selected readings using the published analysis."""
        self._chart.set_replay_position(self._replay.index)
        self._replay_readings.setText(self._chart.replay_readings())

    def _sync_sample_tab(self) -> None:
        """Present the selected sample with shared connectivity across sample views."""
        tab = self._tabs.currentWidget()
        if tab not in (
            self._replay_tab,
            self._groups_tab,
            self._population_tab,
            self._group_behaviour_tab,
        ):
            return

        analysis = self._analysis
        sample = self._replay.sample
        index = self._replay.index
        if analysis is None or sample is None or index is None:
            return

        config = analysis.recording.config
        settings = analysis.group_settings or SpatialGroupSettings()
        groups = self._spatial_groups
        if (
            groups is None
            or sample is not self._group_sample
            or settings != groups.settings
        ):
            groups = identify_groups(sample, config, settings)
            if analysis.group_history:
                groups = replace(
                    groups, persistent_ids=analysis.group_history[index].ids
                )

            self._group_sample = sample
            self._spatial_groups = groups

        if tab is self._replay_tab:
            history = (
                self._replay.recent_samples(self._trajectory_duration)
                if self._show_trajectories.isChecked()
                else ()
            )
            self._replay_view.display(
                config, sample, running=False, groups=groups, history=history
            )
        else:
            structure = measure_groups(
                sample, config, groups, analysis.encounter_distance
            )
            if tab is self._groups_tab:
                self._groups_tab.display(structure)
            elif tab is self._population_tab:
                self._population_tab.display(structure, analysis.values[index])
            else:
                previous = None
                if index > 0 and analysis.group_history:
                    previous_sample = analysis.recording.samples[index - 1]
                    previous_groups = identify_groups(previous_sample, config, settings)
                    previous = GroupObservation(
                        previous_sample,
                        replace(
                            previous_groups,
                            persistent_ids=analysis.group_history[index - 1].ids,
                        ),
                    )

                dynamics = measure_dynamics(
                    structure, GroupObservation(sample, groups), config, previous
                )
                self._group_behaviour_tab.display(
                    structure, analysis.values[index], dynamics
                )

    def _display_metadata(self, analysis: RunAnalysis) -> None:
        """
        Show recording provenance, coverage and the applied analysis threshold.

        :param analysis: Successful recording analysis.
        """
        rows = metadata_rows(analysis)
        self._metadata.setRowCount(len(rows))
        for row, (label, value) in enumerate(rows):
            self._metadata.setItem(row, 0, QTableWidgetItem(label))
            self._metadata.setItem(row, 1, QTableWidgetItem(value))

        self._metadata.item(0, 1).setToolTip(str(analysis.source))
        self._metadata.resizeColumnToContents(0)

    def _display_settings(self, config: Configuration) -> None:
        """
        List the recorded simulation settings in the editor's field order.

        :param config: Applied configuration stored in the recording.
        """
        rows = settings_rows(config)
        self._settings.setRowCount(len(rows))
        for row, (label, value) in enumerate(rows):
            self._settings.setItem(row, 0, QTableWidgetItem(label))
            reading = value if isinstance(value, str) else format_value(value)
            self._settings.setItem(row, 1, QTableWidgetItem(reading))

        self._settings.resizeColumnToContents(0)

    @override
    def closeEvent(self, event: QCloseEvent) -> None:
        """
        Cancel ongoing work while retaining the last successful analysis.

        :param event: Qt window close event.
        """
        if self._job is not None:
            self._cancel_job()

        self._replay.pause()
        super().closeEvent(event)
