"""Present the spatial structure and behaviour of a selected replay sample."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QHeaderView,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from shoalsim.analysis.group_measurement import GroupAnalysis
from shoalsim.analysis.run_analysis import METRICS, format_value
from shoalsim.model.spatial import group_label
from shoalsim.model.state import FloatArray
from shoalsim.ui.shared.viewport import group_colour


def _measurement_table(headings: tuple[str, ...]) -> QTableWidget:
    """
    Create a read-only measurement table.

    :param headings: Column headings in display order.
    :return: Configured table with no data rows.
    """
    table = QTableWidget(0, len(headings))
    table.setHorizontalHeaderLabels(headings)
    table.verticalHeader().hide()
    table.setAlternatingRowColors(True)
    table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    header = table.horizontalHeader()
    header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
    header.setStretchLastSection(True)
    for column, heading in enumerate(headings):
        table.setColumnWidth(
            column, header.fontMetrics().horizontalAdvance(heading) + 20
        )

    return table


class GroupsTab(QWidget):
    """Present the current sample's group measurements."""

    def __init__(self) -> None:
        """Lay out the group summary and per-group measurements."""
        super().__init__()
        layout = QVBoxLayout(self)
        self._structure = QLabel()
        layout.addWidget(self._structure)

        headings = tuple(metric.heading for metric in METRICS)
        self._groups = _measurement_table(("Group", "Fish", *headings))
        layout.addWidget(self._groups, 1)

    def display(self, analysis: GroupAnalysis) -> None:
        """
        Show the selected sample's structure and behavioural measurements.

        :param analysis: Spatial and within-group results for this sample.
        """
        grouped = (
            "—"
            if analysis.grouped_fraction is None
            else f"{analysis.grouped_fraction:.1%}"
        )
        self._structure.setText(
            f"Grouped %  {grouped}  ·  "
            f"Mean Group Size  {format_value(analysis.mean_group_size)}"
        )
        self._groups.setRowCount(len(analysis.groups))
        for row, group in enumerate(analysis.groups):
            label = QTableWidgetItem(group_label(group.component_id))
            label.setBackground(group_colour(group.component_id))
            label.setForeground(Qt.GlobalColor.black)
            self._groups.setItem(row, 0, label)
            self._groups.setItem(row, 1, QTableWidgetItem(str(group.size)))
            for column, metric in enumerate(METRICS, start=2):
                value = getattr(group.behaviour, metric.field)
                self._groups.setItem(row, column, QTableWidgetItem(format_value(value)))


class PopulationTab(QWidget):
    """Compare whole-population measurements with the group aggregates."""

    def __init__(self) -> None:
        """Lay out the comparison table for the selected sample."""
        super().__init__()
        layout = QVBoxLayout(self)
        self._comparison = _measurement_table(
            (
                "Measurement",
                "Whole population",
                "Group-weighted",
                "Individual-weighted",
                "Within-group total",
            )
        )
        self._comparison.setRowCount(len(METRICS))
        header = self._comparison.horizontalHeader()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        layout.addWidget(self._comparison)

    def display(self, analysis: GroupAnalysis, population_values: FloatArray) -> None:
        """
        Show the population and aggregate group readings for this sample.

        :param analysis: Spatial and within-group results for this sample.
        :param population_values: Whole-population readings in METRICS order.
        """
        for row, metric in enumerate(METRICS):
            if metric.field == "close_encounters":
                comparison = (None, None, analysis.aggregate.close_encounters)
            else:
                means = getattr(analysis.aggregate, metric.field)
                comparison = (means.group_weighted, means.individual_weighted, None)

            cells = (
                metric.heading,
                format_value(population_values[row]),
                *(format_value(value) for value in comparison),
            )
            for column, text in enumerate(cells):
                self._comparison.setItem(row, column, QTableWidgetItem(text))
