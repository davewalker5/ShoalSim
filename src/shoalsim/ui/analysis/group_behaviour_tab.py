"""Plot group behaviour in polarisation and rotational order space."""

from math import isfinite, sqrt
from typing import TypeGuard, override

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QPainter,
    QPaintEvent,
    QPen,
    QPixmap,
    QPolygonF,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHeaderView,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from shoalsim.analysis.analysis_tables import GROUP_DETAIL_HEADERS, group_detail_rows
from shoalsim.analysis.group_dynamics import DynamicsObservation
from shoalsim.analysis.group_measurement import GroupAnalysis, GroupMeasurement
from shoalsim.analysis.run_analysis import format_value
from shoalsim.model.state import FloatArray
from shoalsim.ui.analysis.analysis_chart import (
    CHART_EXPORT_SIZE,
    chart_export_palette,
    chart_line_colours,
)
from shoalsim.ui.shared.viewport import group_colour

_MAX_GROUP_RADIUS = 14.0
_POPULATION_RADIUS = 23.0
_TICK_COUNT = 5
_BehaviourPoint = tuple[float | None, float | None]


def _has_coordinates(point: _BehaviourPoint) -> TypeGuard[tuple[float, float]]:
    """
    Check whether both measurements define a position in behavioural space.

    :param point: Unitless polarisation and rotational order, each in [0, 1].
    :return: Whether both measurements are available.
    """
    return all(value is not None and isfinite(value) for value in point)


class GroupBehaviourTab(QWidget):
    """Compare measured group and population behaviour at one replay sample."""

    def __init__(self) -> None:
        """Lay out the scatter plot, its legend and measurement availability."""
        super().__init__()
        layout = QVBoxLayout(self)
        self._plot = _BehaviourPlot()
        layout.addWidget(self._plot, 1)
        self._legend = QLabel("● Group (area proportional to fish count)")
        layout.addWidget(self._legend)
        self._availability = QLabel()
        self._availability.setWordWrap(True)
        layout.addWidget(self._availability)
        self._geometry = self._geometry_table()
        layout.addWidget(self._geometry)

    @staticmethod
    def _geometry_table() -> QTableWidget:
        """Create a read-only group geometry table for display or export.

        :return: Empty table with the group identifier and geometry headings.
        """
        table = QTableWidget(0, len(GROUP_DETAIL_HEADERS))
        table.setHorizontalHeaderLabels(GROUP_DETAIL_HEADERS)
        table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents
        )
        table.verticalHeader().hide()
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        return table

    def capture_chart(self) -> QPixmap:
        """Render the current scatter plot on a fixed-size white canvas."""
        palette = chart_export_palette(self._plot.palette())
        plot = _BehaviourPlot()
        plot.groups = self._plot.groups
        plot.population = self._plot.population
        plot.setFont(self._plot.font())
        plot.setPalette(palette)
        plot.resize(CHART_EXPORT_SIZE)

        image = QPixmap(CHART_EXPORT_SIZE)
        image.fill(palette.base().color())
        plot.render(image)
        return image

    def group_details(self) -> tuple[tuple[str, ...], ...]:
        """Capture the table headings and all displayed readings as CSV rows."""
        table = self._geometry
        columns = range(table.columnCount())
        headers = tuple(table.horizontalHeaderItem(column).text() for column in columns)
        rows = tuple(
            tuple(
                item.text() if (item := table.item(row, column)) else ""
                for column in columns
            )
            for row in range(table.rowCount())
        )
        return (headers, *rows)

    def display(
        self,
        analysis: GroupAnalysis,
        population_values: FloatArray,
        dynamics: DynamicsObservation,
    ) -> None:
        """
        Plot the current sample using readings from the common measurement model.

        :param analysis: Group measurements and sizes.
        :param population_values: Whole-population readings in METRICS order.
        :param dynamics: Motion and neighbour readings for the selected sample.
        """
        groups = []
        for group in analysis.groups:
            point = (group.behaviour.polarisation, group.behaviour.rotational_order)
            if _has_coordinates(point):
                groups.append((group, point))

        polarisation, rotational_order = population_values[:2]
        population = (float(polarisation), float(rotational_order))
        population_available = _has_coordinates(population)
        self._plot.groups = tuple(groups)
        self._plot.population = population if population_available else None
        self._plot.update()

        omitted = analysis.group_count - len(groups)
        messages = []
        if not analysis.groups:
            messages.append("No groups in this sample")
        elif omitted:
            messages.append(f"Groups with undefined readings: {omitted}")

        if population_available:
            messages.append("◇ Whole population")
        else:
            messages.append("Whole population has undefined readings")

        self._availability.setText("  ·  ".join(messages))
        self._display_group_readings(analysis, dynamics)

    def _display_group_readings(
        self, analysis: GroupAnalysis, dynamics: DynamicsObservation
    ) -> None:
        """List geometry, motion and neighbour readings for every group.

        :param analysis: Current sample measurements, including groups without
            defined behavioural plot coordinates.
        :param dynamics: Motion and neighbour readings for the selected sample.
        """
        self._geometry.setRowCount(analysis.group_count)
        for row, values in enumerate(group_detail_rows(analysis, dynamics)):
            for column, value in enumerate(values):
                text = value if isinstance(value, str) else format_value(value)
                item = QTableWidgetItem(text)
                if column == 0:
                    item.setBackground(group_colour(analysis.groups[row].display_id))

                self._geometry.setItem(row, column, item)

        self._geometry.resizeColumnsToContents()


class _BehaviourPlot(QWidget):
    """Draw positions in a fixed, unitless behavioural space."""

    def __init__(self) -> None:
        """Initialise an empty plot with room for ticks and axis labels."""
        super().__init__()
        self.setMinimumSize(320, 230)
        self.groups: tuple[tuple[GroupMeasurement, tuple[float, float]], ...] = ()
        self.population: tuple[float, float] | None = None

    @override
    def paintEvent(self, event: QPaintEvent) -> None:
        """
        Draw the axes, group circles and the hollow population diamond.

        :param event: Qt repaint request.
        """
        area = QRectF(self.rect()).adjusted(66, 28, -28, -58)
        with QPainter(self) as painter:
            painter.fillRect(self.rect(), self.palette().base())
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            self._draw_axes(painter, area)
            self._draw_markers(painter, area)

    def _draw_axes(self, painter: QPainter, area: QRectF) -> None:
        """
        Label both order parameters on fixed zero-to-one axes.

        :param painter: Active widget painter.
        :param area: Plot bounds in widget pixels.
        """
        palette = self.palette()
        grid_colour, axis_colour = chart_line_colours(palette)
        centre = Qt.AlignmentFlag.AlignCenter
        for tick in range(_TICK_COUNT):
            value = tick / (_TICK_COUNT - 1)
            x = area.left() + value * area.width()
            y = area.bottom() - value * area.height()
            painter.setPen(grid_colour)
            painter.drawLine(QPointF(x, area.top()), QPointF(x, area.bottom()))
            painter.drawLine(QPointF(area.left(), y), QPointF(area.right(), y))
            painter.setPen(palette.text().color())
            label = f"{value:g}"
            painter.drawText(QRectF(x - 25, area.bottom() + 5, 50, 22), centre, label)
            painter.drawText(QRectF(area.left() - 42, y - 11, 38, 22), centre, label)

        painter.setPen(axis_colour)
        painter.drawLine(area.topLeft(), area.bottomLeft())
        painter.drawLine(area.bottomLeft(), area.bottomRight())
        painter.setPen(palette.text().color())

        painter.drawText(
            QRectF(area.left(), area.bottom() + 29, area.width(), 22),
            centre,
            "Polarisation",
        )
        painter.save()
        painter.translate(4, area.bottom())
        painter.rotate(-90)
        painter.drawText(QRectF(0, 0, area.height(), 22), centre, "Rotational order")
        painter.restore()

    def _draw_markers(self, painter: QPainter, area: QRectF) -> None:
        """
        Draw larger groups first and keep the population outline above the groups.

        :param painter: Active widget painter.
        :param area: Plot bounds in widget pixels.
        """
        ordered = sorted(self.groups, key=lambda entry: entry[0].size, reverse=True)
        outline = self.palette().text().color()
        painter.setPen(outline)
        if ordered:
            largest = ordered[0][0].size
            for group, point in ordered:
                # Circle area scales with member count relative to the largest
                # plotted group in this sample.
                radius = _MAX_GROUP_RADIUS * sqrt(group.size / largest)
                painter.setBrush(group_colour(group.display_id))
                painter.drawEllipse(self._position(area, point), radius, radius)

        if self.population is not None:
            position = self._position(area, self.population)
            radius = _POPULATION_RADIUS
            painter.setPen(QPen(outline, 2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPolygon(
                QPolygonF(
                    [
                        position + QPointF(0, -radius),
                        position + QPointF(radius, 0),
                        position + QPointF(0, radius),
                        position + QPointF(-radius, 0),
                    ]
                )
            )

    @staticmethod
    def _position(area: QRectF, point: tuple[float, float]) -> QPointF:
        """
        Map unitless order parameters to pixels, with rotation increasing upwards.

        :param area: Plot bounds in widget pixels.
        :param point: Polarisation and rotational order in [0, 1].
        :return: Marker centre in widget pixels.
        """
        polarisation, rotation = point
        return QPointF(
            area.left() + polarisation * area.width(),
            area.bottom() - rotation * area.height(),
        )
