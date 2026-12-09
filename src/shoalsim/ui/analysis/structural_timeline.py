"""Temporary, read-only viewer of detected structural events."""

from typing import override

from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHeaderView,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from shoalsim.analysis.run_analysis import format_value
from shoalsim.analysis.structural_events import StructuralEvent, StructuralEventType
from shoalsim.model.spatial import group_label

_HEADERS = ("Simulation Timestamp", "Simulation Step", "Event description")


def _description(event: StructuralEvent) -> str:
    """Summarise membership evidence and its confirmation status in one row.

    :param event: Detected sample-level transition.
    :return: Human-readable description for the timeline.
    """
    before = ", ".join(group_label(group.group_id) for group in event.before)
    after = ", ".join(group_label(group.group_id) for group in event.after)
    transition = f"{before} → {after}" if before and after else before or after
    if event.kind is StructuralEventType.DEPARTURE:
        transition = f"{before} → ungrouped"
    elif event.kind is StructuralEventType.ARRIVAL:
        transition = f"Ungrouped → {after}"

    kind = (
        f"{event.kind} (initial sample)" if event.previous_step is None else event.kind
    )
    persisted = ""
    if event.persistent_fish_indices:
        persisted = f", {len(event.persistent_fish_indices)} persisted"

    return (
        f"{kind} · {transition} · {len(event.fish_indices)} fish"
        f"{persisted} · {event.status}"
    )


class _EventTable(QAbstractTableModel):
    """Format event rows on demand so long recordings remain browsable."""

    def __init__(self, parent: QWidget) -> None:
        """Create an empty event table owned by the timeline dialog.

        :param parent: Owning timeline dialog.
        """
        super().__init__(parent)
        self._events: tuple[StructuralEvent, ...] = ()

    def set_events(self, events: tuple[StructuralEvent, ...]) -> None:
        """Replace the table with the current recording's event sequence.

        :param events: Chronologically ordered structural events.
        """
        self.beginResetModel()
        self._events = events
        self.endResetModel()

    @override
    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:
        """Return the number of events at the table root.

        :param parent: Qt model parent index.
        :return: Number of displayed events.
        """
        return 0 if parent.isValid() else len(self._events)

    @override
    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:
        """Return the number of displayed attributes.

        :param parent: Qt model parent index.
        :return: Column count at the table root.
        """
        return 0 if parent.isValid() else len(_HEADERS)

    @override
    def headerData(
        self,
        section: int,
        orientation: Qt.Orientation,
        role: int = Qt.ItemDataRole.DisplayRole,
    ) -> str | None:
        """Return a visible heading for a timeline column.

        :param section: Requested header index.
        :param orientation: Horizontal or vertical header orientation.
        :param role: Qt display role.
        :return: Column heading when applicable.
        """
        if (
            orientation == Qt.Orientation.Horizontal
            and role == Qt.ItemDataRole.DisplayRole
        ):
            return _HEADERS[section]

        return None

    @override
    def data(
        self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole
    ) -> str | None:
        """Display one timestamp, step or event description.

        :param index: Requested table cell.
        :param role: Qt display role.
        :return: Formatted cell value when applicable.
        """
        if not index.isValid() or role != Qt.ItemDataRole.DisplayRole:
            return None

        event = self._events[index.row()]
        if index.column() == 0:
            return f"{format_value(event.timestamp)} s"

        if index.column() == 1:
            return str(event.step)

        return _description(event)


class StructuralTimeline(QDialog):
    """Display the recording's raw structural events and persistence outcomes."""

    def __init__(self, parent: QWidget) -> None:
        """Build the timeline table and its bottom-right Close button.

        :param parent: Analysis window that owns the viewer.
        """
        super().__init__(parent)
        self.setWindowTitle("Timeline")
        self.resize(780, 440)
        self._model = _EventTable(self)
        table = QTableView()
        table.setModel(self._model)
        table.verticalHeader().hide()
        header = table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setStretchLastSection(True)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(table)
        layout.addWidget(buttons)

    def open_for(self, events: tuple[StructuralEvent, ...]) -> None:
        """Present the events for the recording currently open in Analysis.

        :param events: Structural events in sample order.
        """
        self._model.set_events(events)
        self.open()
