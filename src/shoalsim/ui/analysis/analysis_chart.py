"""Interactive time-series plot for the recorded behavioural measurements."""

from typing import override

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPaintEvent,
    QPalette,
    QPen,
    QPixmap,
    QWheelEvent,
)
from PySide6.QtWidgets import QApplication, QToolTip, QWidget

from shoalsim.analysis.run_analysis import (
    CHART_METRICS,
    METRICS,
    RunAnalysis,
    format_value,
)
from shoalsim.model.state import FloatArray

_TICK_COUNT = 5
_LEGEND_HEIGHT = 32
CHART_EXPORT_SIZE = QSize(1200, 600)
_EXPORT_COLOURS = (
    (QPalette.ColorRole.Base, "#ffffff"),
    (QPalette.ColorRole.Text, "#000000"),
    (QPalette.ColorRole.Midlight, "#dedede"),
    (QPalette.ColorRole.Highlight, "#308cc6"),
    (QPalette.ColorRole.Link, "#0000ff"),
)


def chart_export_palette(palette: QPalette) -> QPalette:
    """Apply the standard light chart colours to a copy of the palette."""
    result = QPalette(palette)
    for role, colour in _EXPORT_COLOURS:
        result.setColor(role, QColor(colour))

    return result


def chart_line_colours(palette: QPalette) -> tuple[QColor, QColor]:
    """Blend grid and axis strokes from the plot background and label colours."""
    background = palette.base().color().getRgb()[:3]
    text = palette.text().color().getRgb()[:3]
    grid = QColor(
        *(round(base + 0.48 * (ink - base)) for base, ink in zip(background, text))
    )
    axis = QColor(
        *(round(base + 0.72 * (ink - base)) for base, ink in zip(background, text))
    )
    return grid, axis


class AnalysisChart(QWidget):
    """Plot compatible series with zoom, pan and nearest-sample inspection."""

    time_selected = Signal(float)

    def __init__(self) -> None:
        """Initialise an empty chart."""
        super().__init__()
        self.setMinimumSize(420, 270)
        self.setMouseTracking(True)
        self._analysis: RunAnalysis | None = None
        self._columns: tuple[int, ...] = ()
        self._values: FloatArray = np.empty((0, 0))
        self._full_range = (0.0, 1.0)
        self._time_range = self._full_range
        self._value_range = (0.0, 1.0)
        self._press: QPointF | None = None
        self._drag_x: float | None = None
        self._replay_index: int | None = None
        self._plot: QPixmap | None = None
        self._plot_key: tuple[QSize, float, int, QFont, tuple[float, float]] | None = (
            None
        )

    def display(self, analysis: RunAnalysis, columns: tuple[int, ...]) -> None:
        """
        Plot the chosen metrics, resetting the time range for a new recording.

        :param analysis: Recorded measurements.
        :param columns: Indices of compatible metric columns.
        :raises ValueError: The requested metrics are unavailable or use mixed units.
        """
        group_values = analysis.group_values
        column_count = len(METRICS) if group_values is None else len(CHART_METRICS)
        if not columns or min(columns) < 0 or max(columns) >= column_count:
            raise ValueError("Select at least one available chart metric.")

        units = {CHART_METRICS[column].unit for column in columns}
        if len(units) != 1:
            raise ValueError("Chart metrics must share a unit.")

        same_recording = (
            self._analysis is not None
            and self._analysis.recording is analysis.recording
        )
        self._analysis = analysis
        self._columns = columns
        first, last = float(analysis.times[0]), float(analysis.times[-1])
        padding = analysis.recording.config.time_step / 2 if first == last else 0.0
        self._full_range = (first - padding, last + padding)
        values = analysis.values
        if group_values is not None and max(columns) >= len(METRICS):
            values = np.column_stack((values, group_values))

        self._values = values[:, columns]
        valid = self._values[np.isfinite(self._values)]
        if CHART_METRICS[columns[0]].unit == "unitless" or not valid.size:
            self._value_range = (0.0, 1.0)
        else:
            low, high = float(valid.min()), float(valid.max())
            padding = (high - low) * 0.05 or max(abs(high) * 0.05, 0.1)
            self._value_range = (max(0.0, low - padding), high + padding)

        if not same_recording:
            self._time_range = self._full_range
            self._replay_index = None

        self._plot = None
        self.update()

    def capture_chart(self) -> QPixmap:
        """Render the current view as a fixed-size PNG source for both exports.

        :return: White 1200 × 600 pixel chart with the current range and marker.
        """
        # Lay out the export on a separate chart so neither the live theme
        # nor the on-screen dimensions determine the PNG's appearance.
        chart = AnalysisChart()
        if self._analysis is not None:
            chart.display(self._analysis, self._columns)
            chart._time_range = self._time_range
            chart._replay_index = self._replay_index

        palette = chart_export_palette(chart.palette())

        chart.setPalette(palette)
        chart.resize(CHART_EXPORT_SIZE)
        image = QPixmap(CHART_EXPORT_SIZE)
        image.fill(palette.base().color())
        chart.render(image)
        return image

    def set_replay_position(self, index: int | None) -> None:
        """
        Move the marker to a recorded sample without changing the plotted range.

        :param index: Recorded sample index, or None to hide the marker.
        """
        if index != self._replay_index:
            self._replay_index = index
            self.update()

    def replay_readings(self) -> str:
        """
        Report the selected metrics at the replay position.

        :return: Formatted readings, including unavailable values.
        """
        if self._analysis is None or self._replay_index is None:
            return ""

        values = self._values[self._replay_index]
        return " · ".join(
            f"{CHART_METRICS[column].heading}  {format_value(value)}"
            for column, value in zip(self._columns, values, strict=True)
        )

    def reset_range(self) -> None:
        """Restore the full recorded time range."""
        self._time_range = self._full_range
        self.update()

    def _plot_area(self) -> QRectF:
        """
        Reserve space for tick labels, axis titles and the legend.

        :return: Plot rectangle in widget pixels.
        """
        legend_height = _LEGEND_HEIGHT
        if len(self._columns) > 1 and max(self._columns) >= len(METRICS):
            legend_height += (len(self._columns) - 1) * self.fontMetrics().height()

        return QRectF(self.rect()).adjusted(96, legend_height, -28, -58)

    def _series_colour(self, index: int) -> QColor:
        """
        Choose a palette-aware colour for one displayed series.

        :param index: Position in the plot legend.
        :return: Series colour.
        """
        if index == 0:
            return self.palette().highlight().color()

        if index == 2:
            return self.palette().link().color()

        return self.palette().text().color()

    def _series_pen(self, index: int) -> QPen:
        """
        Distinguish the third comparison series with a dashed line.

        :param index: Position in the plot legend.
        :return: Pen shared by the series and its legend swatch.
        """
        style = Qt.PenStyle.DashLine if index == 2 else Qt.PenStyle.SolidLine
        return QPen(self._series_colour(index), 1.5, style)

    @override
    def paintEvent(self, event: QPaintEvent) -> None:
        """
        Draw axes, labels and the recorded series.

        :param event: Qt paint request.
        """
        painter = QPainter(self)
        if self._analysis is None:
            painter.fillRect(self.rect(), self.palette().base())
            painter.drawText(
                self.rect(), Qt.AlignmentFlag.AlignCenter, "Open a run recording."
            )
            return

        area = self._plot_area()
        ratio = self.devicePixelRatioF()
        key = (
            self.size(),
            ratio,
            self.palette().cacheKey(),
            self.font(),
            self._time_range,
        )

        # The recorded series stays fixed during replay. Reuse its painted
        # image until the chart data, view range or display geometry changes.
        if self._plot is None or key != self._plot_key:
            plot = QPixmap(self.size() * ratio)
            plot.setDevicePixelRatio(ratio)
            plot.fill(self.palette().base().color())
            with QPainter(plot) as plot_painter:
                plot_painter.setFont(self.font())
                self._draw_axes(plot_painter, area)
                self._draw_series(plot_painter, area)

            self._plot = plot
            self._plot_key = key

        painter.drawPixmap(0, 0, self._plot)
        self._draw_replay_marker(painter, area)

    def _marker_position(self, area: QRectF) -> float | None:
        """
        Locate the replay time within the visible horizontal axis.

        :param area: Plot rectangle in widget pixels.
        :return: Marker x coordinate, or None when outside the visible range.
        """
        if self._analysis is None or self._replay_index is None:
            return None

        time = self._analysis.times[self._replay_index]
        start, end = self._time_range
        if start <= time <= end:
            return area.left() + (time - start) * area.width() / (end - start)

        return None

    def _draw_replay_marker(self, painter: QPainter, area: QRectF) -> None:
        """
        Mark the recorded time and highlight each available reading.

        :param painter: Active widget painter.
        :param area: Plot rectangle in widget pixels.
        """
        analysis, row = self._analysis, self._replay_index
        x = self._marker_position(area)
        if analysis is None or row is None or x is None:
            return

        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(self.palette().text().color(), 1, Qt.PenStyle.DashLine))
        painter.drawLine(QPointF(x, area.top()), QPointF(x, area.bottom()))
        low, high = self._value_range
        painter.setPen(QPen(self.palette().base().color(), 1.5))
        for index, value in enumerate(self._values[row]):
            if np.isfinite(value):
                y = area.bottom() - (value - low) * area.height() / (high - low)
                painter.setBrush(self._series_colour(index))
                painter.drawEllipse(QPointF(x, y), 4, 4)

    def _time_at(self, x: float, area: QRectF) -> float:
        """
        Convert a horizontal chart coordinate to simulation time.

        :param x: Pointer position in widget pixels.
        :param area: Plot rectangle in widget pixels.
        :return: Simulation time at the pointer in seconds.
        """
        start, end = self._time_range
        return start + (x - area.left()) * (end - start) / area.width()

    def _draw_axes(self, painter: QPainter, area: QRectF) -> None:
        """
        Draw axis ticks, grid and legend using the current view ranges.

        :param painter: Active widget painter.
        :param area: Plot rectangle in widget pixels.
        """
        palette = self.palette()
        grid_colour, axis_colour = chart_line_colours(palette)
        centre = Qt.AlignmentFlag.AlignCenter

        # The time axis follows the visible interval, while the metric scale
        # stays fixed as the reader zooms or pans.
        for tick in range(_TICK_COUNT):
            fraction = tick / (_TICK_COUNT - 1)
            x = area.left() + area.width() * fraction
            y = area.bottom() - area.height() * fraction
            painter.setPen(grid_colour)
            painter.drawLine(QPointF(x, area.top()), QPointF(x, area.bottom()))
            painter.drawLine(QPointF(area.left(), y), QPointF(area.right(), y))
            painter.setPen(palette.text().color())
            start, end = self._time_range
            painter.drawText(
                QRectF(x - 36, area.bottom() + 4, 72, 20),
                centre,
                f"{start + (end - start) * fraction:.6g}",
            )
            low, high = self._value_range
            painter.drawText(
                QRectF(area.left() - 72, y - 10, 66, 20),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                f"{low + (high - low) * fraction:.6g}",
            )

        painter.setPen(axis_colour)
        painter.drawLine(area.topLeft(), area.bottomLeft())
        painter.drawLine(area.bottomLeft(), area.bottomRight())
        painter.setPen(palette.text().color())

        painter.drawText(
            QRectF(area.left(), area.bottom() + 28, area.width(), 22),
            centre,
            "Simulation time (s)",
        )
        painter.save()
        painter.translate(9, area.bottom())
        painter.rotate(-90)
        painter.drawText(
            QRectF(0, 0, area.height(), 18),
            centre,
            CHART_METRICS[self._columns[0]].unit,
        )
        painter.restore()

        # Stack comparison labels vertically to fit long metric names.
        legend_x, legend_y = area.left(), 20
        stacked = area.top() > _LEGEND_HEIGHT
        for index, column in enumerate(self._columns):
            label = CHART_METRICS[column].label
            painter.setPen(self._series_pen(index))
            painter.drawLine(
                QPointF(legend_x, legend_y - 4), QPointF(legend_x + 16, legend_y - 4)
            )
            painter.drawText(QPointF(legend_x + 22, legend_y), label)
            if stacked:
                legend_y += painter.fontMetrics().height()
            else:
                legend_x += painter.fontMetrics().horizontalAdvance(label) + 34

    def _draw_series(self, painter: QPainter, area: QRectF) -> None:
        """
        Draw visible sample segments, breaking the path at unavailable values.

        :param painter: Active widget painter.
        :param area: Plot rectangle in widget pixels.
        """
        analysis = self._analysis
        start, end = self._time_range
        low, high = self._value_range

        # Include the samples just outside the view so lines can reach its edges
        # when the visible time range starts or ends between recorded samples.
        first = max(0, analysis.times.searchsorted(start) - 1)
        last = analysis.times.searchsorted(end, side="right") + 1
        x = area.left() + (analysis.times[first:last] - start) * (
            area.width() / (end - start)
        )
        painter.setClipRect(area.adjusted(-1, -1, 1, 1))
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        for index, values in enumerate(self._values[first:last].T):
            available = np.isfinite(values)
            y = area.bottom() - (values - low) * (area.height() / (high - low))
            painter.setPen(self._series_pen(index))
            path = QPainterPath()

            # Leave gaps where a metric is unavailable. A lone valid reading
            # still represents a recorded observation and is drawn as a point.
            edges = np.flatnonzero(np.diff(available, prepend=False, append=False))
            for left, right in edges.reshape(-1, 2):
                path.moveTo(x[left], y[left])
                for sample in range(left + 1, right):
                    path.lineTo(x[sample], y[sample])

                if right == left + 1:
                    painter.drawPoint(QPointF(x[left], y[left]))

            painter.drawPath(path)

    def _set_range(self, start: float, width: float) -> None:
        """
        Set a time range constrained to the full plot extent.

        :param start: Requested start time in seconds.
        :param width: Requested duration in seconds.
        """
        first, last = self._full_range
        width = min(width, last - first)
        start = max(first, min(start, last - width))
        self._time_range = (start, start + width)
        self.update()

    @override
    def wheelEvent(self, event: QWheelEvent) -> None:
        """
        Zoom around the pointer, down to one recorded interval.

        :param event: Qt scroll event.
        """
        area = self._plot_area()
        if self._analysis is None or not area.contains(event.position()):
            event.ignore()
            return

        steps = event.angleDelta().y()
        if not steps:
            event.ignore()
            return

        start, end = self._time_range
        width = end - start
        fraction = (event.position().x() - area.left()) / area.width()
        interval = self._analysis.recording.interval

        # The recording interval limits zoom because it sets the spacing between
        # each observation. Keep the time under the pointer anchored where
        # the recording bounds allow.
        minimum_span = interval * self._analysis.recording.config.time_step
        zoomed = max(minimum_span, width * 0.8 ** (steps / 120))
        self._set_range(start + fraction * (width - zoomed), zoomed)
        event.accept()

    @override
    def mousePressEvent(self, event: QMouseEvent) -> None:
        """
        Track a primary-button gesture that starts inside the plot.

        :param event: Qt mouse press event.
        """
        if (
            event.button() == Qt.MouseButton.LeftButton
            and self._analysis is not None
            and self._plot_area().contains(event.position())
        ):
            self._press = event.position()
            QToolTip.hideText()
        else:
            event.ignore()

    @override
    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        """
        Select a replay time on a click and finish a pan without seeking.

        :param event: Qt mouse release event.
        """
        if event.button() != Qt.MouseButton.LeftButton or self._press is None:
            event.ignore()
            return

        area = self._plot_area()
        distance = (event.position() - self._press).manhattanLength()
        selecting = self._drag_x is None and distance < QApplication.startDragDistance()
        self._press = None
        self._drag_x = None
        if selecting and area.contains(event.position()):
            self.time_selected.emit(self._time_at(event.position().x(), area))

    @override
    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        """
        Pan while dragging or inspect the nearest actual recorded sample.

        :param event: Qt pointer motion event.
        """
        analysis = self._analysis
        area = self._plot_area()
        x = event.position().x()
        start, end = self._time_range
        if self._press is not None:
            # Small pointer movements are part of a click. Panning starts
            # only after the platform's drag threshold has been crossed.
            if self._drag_x is None:
                distance = (event.position() - self._press).manhattanLength()
                if distance < QApplication.startDragDistance():
                    return

                self._drag_x = self._press.x()

            shift = (self._drag_x - x) * (end - start) / area.width()
            self._drag_x = x
            self._set_range(start + shift, end - start)
            return

        if analysis is None or not area.contains(event.position()):
            QToolTip.hideText()
            return

        # Hover reports the closest recorded snapshot, so the tooltip shows
        # measured values even where the line joins two observations.
        time = self._time_at(x, area)
        after = min(len(analysis.times) - 1, analysis.times.searchsorted(time))
        before = max(0, after - 1)
        index = min(
            (before, after), key=lambda sample: abs(analysis.times[sample] - time)
        )
        step = analysis.recording.samples[index].step
        lines = [f"Step {step} · {format_value(analysis.times[index])} s"]
        for column, value in zip(self._columns, self._values[index], strict=True):
            metric = CHART_METRICS[column]
            reading = format_value(value)
            lines.append(f"{metric.heading}  {reading}")

        QToolTip.showText(event.globalPosition().toPoint(), "\n".join(lines), self)
