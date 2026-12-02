"""Independent desktop workspace for analysing one saved simulation run."""

from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from pathlib import Path
from queue import SimpleQueue
from threading import Event
from typing import override

from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt, QTimer
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QTableView,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from shoalsim.analysis import METRICS, RunAnalysis, analyse, format_value
from shoalsim.analysis_chart import AnalysisChart
from shoalsim.configuration import MODEL_VERSION, NUMERIC_CONTROLS, Configuration
from shoalsim.measurement import DEFAULT_ENCOUNTER_DISTANCE
from shoalsim.parameters import CHOICES, GROUPS
from shoalsim.recording import SCHEMA_VERSION, RunRecording

_SAMPLE_HEADERS = ("Step", "Simulation time (s)", *(m.heading for m in METRICS))
_SUMMARY_HEADERS = (
    "Metric",
    "Valid",
    "Unavailable",
    "Minimum",
    "Maximum",
    "Mean",
    "Median",
    "SD",
)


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
        return 0 if parent.isValid() else len(_SAMPLE_HEADERS)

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
            return _SAMPLE_HEADERS[section]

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
        self.setWindowTitle("ShoalSim — Analysis")
        self.resize(1060, 675)
        self._analysis: RunAnalysis | None = None
        self._job: Future[RunAnalysis] | None = None
        self._cancelled = Event()
        self._progress_updates: SimpleQueue[int] = SimpleQueue()
        self._poller = QTimer(self)
        self._poller.setInterval(50)
        self._poller.timeout.connect(self._poll)

        self._file_dialog = QFileDialog(self, "Open run recording")
        self._file_dialog.setFileMode(QFileDialog.FileMode.ExistingFile)
        self._file_dialog.setNameFilter("Run recordings (*.json);;All files (*)")
        self._file_dialog.fileSelected.connect(self._load)
        self._open = QPushButton("Open recording…")
        self._open.clicked.connect(self._file_dialog.open)

        self._threshold = QDoubleSpinBox()
        self._threshold.setRange(
            0, NUMERIC_CONTROLS["width"].maximum + NUMERIC_CONTROLS["height"].maximum
        )
        self._threshold.setDecimals(3)
        self._threshold.setSuffix(" BL")
        self._threshold.setValue(DEFAULT_ENCOUNTER_DISTANCE)
        self._threshold.setKeyboardTracking(False)
        self._threshold.valueChanged.connect(self._recalculate)

        self._status = QLabel("Open a recording to begin analysis.")
        self._status.setWordWrap(True)
        self._status.setTextFormat(Qt.TextFormat.PlainText)
        self._progress = QProgressBar()
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        self._cancel = QPushButton("Cancel")
        self._cancel.clicked.connect(self._cancel_job)
        self._cancel.setEnabled(False)

        self._chart = AnalysisChart()
        self._metric_choice = QComboBox()
        for index, metric in enumerate(METRICS):
            self._metric_choice.addItem(metric.heading, (index,))

        self._metric_choice.addItem("Polarisation and rotational order", (0, 1))
        self._metric_choice.setCurrentIndex(self._metric_choice.count() - 1)
        self._metric_choice.currentIndexChanged.connect(self._update_chart)
        self._reset_zoom = QPushButton("Reset View")
        self._reset_zoom.clicked.connect(self._chart.reset_range)
        self._summary = QTableWidget(len(METRICS), len(_SUMMARY_HEADERS))
        self._settings = _details_table("Setting")
        self._metadata = _details_table("Field")
        self._samples = _SampleTable(self)
        self._tabs = QTabWidget()
        self._tabs.setEnabled(False)
        self._build_layout()

    def _build_layout(self) -> None:
        """Arrange recording controls above the chart, samples and statistics."""
        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setSpacing(4)
        controls = QHBoxLayout()
        controls.addWidget(self._open)
        controls.addStretch()
        label = QLabel("Encounter threshold")
        label.setBuddy(self._threshold)
        controls.addWidget(label)
        controls.addWidget(self._threshold)
        layout.addLayout(controls)
        tabs = self._tabs
        tabs.addTab(self._chart_tab(), "Time series")

        samples = QTableView()
        samples.setModel(self._samples)
        samples.setAlternatingRowColors(True)
        samples.verticalHeader().hide()
        header = samples.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        header.setStretchLastSection(True)
        for column, heading in enumerate(_SAMPLE_HEADERS):
            samples.setColumnWidth(
                column, header.fontMetrics().horizontalAdvance(heading) + 24
            )

        tabs.addTab(samples, "Samples")
        tabs.addTab(self._summary_tab(), "Summary statistics")
        tabs.addTab(self._settings, "Simulation Settings")
        tabs.addTab(self._metadata, "Recording Metadata")
        layout.addWidget(tabs, 1)

        activity = QHBoxLayout()
        activity.addWidget(self._status, 1)
        activity.addWidget(self._progress)
        activity.addWidget(self._cancel)
        layout.addLayout(activity)
        self.setCentralWidget(central)

    def _chart_tab(self) -> QWidget:
        """
        Add series selection and time navigation controls above the plot.

        :return: Time-series tab.
        """
        tab = QWidget()
        layout = QVBoxLayout(tab)
        controls = QHBoxLayout()
        controls.addWidget(self._metric_choice)
        controls.addWidget(self._reset_zoom)
        controls.addStretch()
        layout.addLayout(controls)
        layout.addWidget(self._chart, 1)
        instructions = QLabel(
            "Scroll to zoom · Drag to pan · Hover to inspect a sample"
        )
        layout.addWidget(instructions)
        return tab

    def _summary_tab(self) -> QWidget:
        """
        Add the descriptive statistics with their calculation convention.

        :return: Summary statistics tab.
        """
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self._summary.setHorizontalHeaderLabels(_SUMMARY_HEADERS)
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

    def _recalculate(self) -> None:
        """Apply the edited threshold to the currently loaded recording."""
        if self._analysis is not None:
            self._start_job(self._analysis.source, self._analysis.recording)

    def _start_job(self, source: Path, recording: RunRecording | None) -> None:
        """
        Run file loading and numerical work outside the GUI thread.

        :param source: Original recording path.
        :param recording: In-memory recording for recalculation, if available.
        """
        if self._job is not None:
            return

        self._cancelled = Event()
        self._progress_updates = SimpleQueue()
        self._open.setEnabled(False)
        self._threshold.setEnabled(False)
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
        )
        executor.shutdown(wait=False)
        self._poller.start()

    def _cancel_job(self) -> None:
        """Request cancellation without disturbing the last published result."""
        self._cancelled.set()
        self._cancel.setEnabled(False)
        self._status.setText("Cancelling analysis…")

    def _poll(self) -> None:
        """Update progress and publish only a completed, uncancelled dataset."""
        while not self._progress_updates.empty():
            percent = self._progress_updates.get_nowait()
            if not self._cancelled.is_set():
                self._progress.setRange(0, 100)
                self._progress.setValue(percent)
                self._status.setText("Analysing recorded samples…")

        if self._job is None or not self._job.done():
            return

        job, self._job = self._job, None
        self._poller.stop()
        self._progress.setRange(0, 100)
        self._cancel.setEnabled(False)
        self._open.setEnabled(True)
        self._threshold.setEnabled(True)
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
        if self._analysis is not None:
            previous = self._threshold.blockSignals(True)
            self._threshold.setValue(self._analysis.encounter_distance)
            self._threshold.blockSignals(previous)

    def _display(self, analysis: RunAnalysis) -> None:
        """
        Refresh all analytical views with one completed result.

        :param analysis: Successful recording analysis.
        """
        self._analysis = analysis
        self._display_metadata(analysis)
        self._display_settings(analysis.recording.config)
        self._samples.display(analysis)
        for row, (metric, summary) in enumerate(zip(METRICS, analysis.summaries)):
            cells = (
                metric.heading,
                str(summary.valid),
                str(summary.unavailable),
                format_value(summary.minimum),
                format_value(summary.maximum),
                format_value(summary.mean),
                format_value(summary.median),
                format_value(summary.standard_deviation),
            )
            for column, value in enumerate(cells):
                self._summary.setItem(row, column, QTableWidgetItem(value))

        self._update_chart()
        self._tabs.setEnabled(True)

    def _update_chart(self) -> None:
        """Plot the selected metric or compatible combination."""
        if self._analysis is not None:
            self._chart.display(self._analysis, self._metric_choice.currentData())

    def _display_metadata(self, analysis: RunAnalysis) -> None:
        """
        Show recording provenance, coverage and the applied analysis threshold.

        :param analysis: Successful recording analysis.
        """
        recording = analysis.recording
        config = recording.config
        coverage = (
            "Recording interrupted. Results cover the retained samples."
            if recording.interrupted
            else "Coverage ends at the last saved sample."
        )
        rows = (
            ("Filename", analysis.source.name),
            ("Population (fish)", str(config.population)),
            ("Seed", str(config.seed)),
            ("Timestep (s)", format_value(config.time_step)),
            ("Sample interval (steps)", str(recording.interval)),
            (
                "Sample interval (s)",
                format_value(recording.interval * config.time_step),
            ),
            (
                "Recorded steps",
                f"{recording.samples[0].step}–{recording.samples[-1].step}",
            ),
            (
                "Recorded time (s)",
                f"{format_value(analysis.times[0])}–{format_value(analysis.times[-1])}",
            ),
            ("Samples", f"{len(recording.samples):,}"),
            ("Model version", str(MODEL_VERSION)),
            ("Recording schema version", str(SCHEMA_VERSION)),
            ("Metrics version", str(analysis.metric_version)),
            ("Encounter threshold (BL)", format_value(analysis.encounter_distance)),
            ("Coverage", coverage),
        )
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
        names = [name for _, group in GROUPS for name in group]
        self._settings.setRowCount(len(names))
        for row, name in enumerate(names):
            value = getattr(config, name)
            if name in CHOICES:
                label = CHOICES[name][0]
                reading = value.value
            else:
                label = NUMERIC_CONTROLS[name].label
                reading = format_value(value)

            self._settings.setItem(row, 0, QTableWidgetItem(label))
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

        super().closeEvent(event)
