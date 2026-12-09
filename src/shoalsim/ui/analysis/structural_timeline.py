"""Tabulate structural and rotational events for a recorded run."""

from typing import override

from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt, Signal
from PySide6.QtWidgets import QHeaderView, QTableView, QVBoxLayout, QWidget

from shoalsim.analysis.analysis_tables import EVENT_HEADERS, EventRow, event_rows
from shoalsim.analysis.run_analysis import RunAnalysis, format_value


class _EventTable(QAbstractTableModel):
    """Expose event rows without allocating a widget for every cell."""

    def __init__(self, parent: QWidget) -> None:
        """Create an empty event model.

        :param parent: Owning timeline tab.
        """
        super().__init__(parent)
        self.rows: tuple[EventRow, ...] = ()

    def display(self, analysis: RunAnalysis) -> None:
        """Replace the displayed event rows.

        :param analysis: Completed recording analysis.
        """
        rows = event_rows(analysis)
        self.beginResetModel()
        self.rows = rows
        self.endResetModel()

    @override
    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:
        """Return the number of events at the table root.

        :param parent: Qt model parent index.
        :return: Number of displayed events.
        """
        return 0 if parent.isValid() else len(self.rows)

    @override
    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:
        """Return the number of columns at the table root.

        :param parent: Qt model parent index.
        :return: Number of columns.
        """
        return 0 if parent.isValid() else len(EVENT_HEADERS)

    @override
    def headerData(
        self,
        section: int,
        orientation: Qt.Orientation,
        role: int = Qt.ItemDataRole.DisplayRole,
    ) -> str | None:
        """Return the visible column heading.

        :param section: Column index.
        :param orientation: Header orientation.
        :param role: Requested Qt data role.
        :return: Heading text for horizontal display requests.
        """
        if (
            role == Qt.ItemDataRole.DisplayRole
            and orientation == Qt.Orientation.Horizontal
            and 0 <= section < len(EVENT_HEADERS)
        ):
            return EVENT_HEADERS[section]

        return None

    @override
    def data(
        self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole
    ) -> str | None:
        """Format a time, step or event description for display.

        :param index: Requested table cell.
        :param role: Requested Qt data role.
        :return: Cell text for display or a tooltip.
        """
        if not index.isValid() or role not in (
            Qt.ItemDataRole.DisplayRole,
            Qt.ItemDataRole.ToolTipRole,
        ):
            return None

        value = self.rows[index.row()][index.column()]
        return format_value(value) if isinstance(value, float) else str(value)


class StructuralTimeline(QWidget):
    """Present a read-only event table with replay navigation."""

    time_selected = Signal(float)

    def __init__(self) -> None:
        """Build the timeline table and connect row activation to replay."""
        super().__init__()
        self._model = _EventTable(self)
        table = QTableView()
        table.setModel(self._model)
        table.setAlternatingRowColors(True)
        table.verticalHeader().hide()
        header = table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setStretchLastSection(True)
        table.activated.connect(self._seek_event)
        layout = QVBoxLayout(self)
        layout.addWidget(table)

    def display(self, analysis: RunAnalysis) -> None:
        """Show the same event rows as the Event Timeline worksheet.

        :param analysis: Current recording analysis.
        """
        self._model.display(analysis)

    def _seek_event(self, index: QModelIndex) -> None:
        """Seek replay to the selected event's onset.

        :param index: Activated table cell.
        """
        if index.isValid():
            self.time_selected.emit(self._model.rows[index.row()][0])
