"""Read-only analysis tab of detected structural events."""

from typing import override

from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt
from PySide6.QtWidgets import (
    QHeaderView,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from shoalsim.analysis.analysis_tables import EVENT_HEADERS, event_description
from shoalsim.analysis.run_analysis import format_value
from shoalsim.analysis.structural_events import StructuralEvent


class _EventTable(QAbstractTableModel):
    """Format event rows on demand so long recordings remain browsable."""

    def __init__(self, parent: QWidget) -> None:
        """Create an empty event table owned by the timeline tab.

        :param parent: Owning timeline tab.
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
        return 0 if parent.isValid() else len(EVENT_HEADERS)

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
            return EVENT_HEADERS[section]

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

        return event_description(event)


class StructuralTimeline(QWidget):
    """Display the recording's structural events and persistence outcomes."""

    def __init__(self) -> None:
        """Build the read-only timeline table."""
        super().__init__()
        self._model = _EventTable(self)
        table = QTableView()
        table.setModel(self._model)
        table.verticalHeader().hide()
        table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents
        )
        table.horizontalHeader().setStretchLastSection(True)
        layout = QVBoxLayout(self)
        layout.addWidget(table)

    def display(self, events: tuple[StructuralEvent, ...]) -> None:
        """Show the events for the recording currently open in Analysis.

        :param events: Structural events in sample order.
        """
        self._model.set_events(events)
