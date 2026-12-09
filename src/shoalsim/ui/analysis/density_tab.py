"""Show occupancy and mean-density maps for a selected recording interval."""

from typing import override

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QImage,
    QPainter,
    QPaintEvent,
    QPalette,
    QPixmap,
    QShowEvent,
)
from PySide6.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QWidget

from shoalsim.analysis.density import spatial_maps
from shoalsim.analysis.run_analysis import format_value
from shoalsim.model.state import FloatArray
from shoalsim.persistence.analysis_preset import DEFAULT_GRID_SIZE
from shoalsim.persistence.recording import MAX_SNAPSHOTS, RunRecording
from shoalsim.ui.analysis.analysis_chart import chart_export_palette, chart_line_colours


def _colour_ramp(stops: list[tuple[int, int, int]]) -> np.ndarray:
    """Interpolate a 256-colour lookup table from evenly spaced RGB stops."""
    positions = np.linspace(0, 255, len(stops))
    return np.column_stack(
        [np.interp(np.arange(256), positions, channel) for channel in np.array(stops).T]
    ).astype(np.uint8)


# ColorBrewer YlOrRd, from pale yellow for empty cells to deep red.
_COLOURS = _colour_ramp(
    [
        (255, 255, 204),
        (255, 237, 160),
        (254, 217, 118),
        (254, 178, 76),
        (253, 141, 60),
        (252, 78, 42),
        (227, 26, 28),
        (189, 0, 38),
        (128, 0, 38),
    ]
)


def _image(pixels: np.ndarray) -> QImage:
    """Copy a contiguous RGB array into a Qt image with independent storage."""
    height, width, _ = pixels.shape
    return QImage(
        pixels.data, width, height, pixels.strides[0], QImage.Format.Format_RGB888
    ).copy()


class _SpatialMap(QWidget):
    """Draw a heat map with the arena's aspect ratio and a labelled colour scale."""

    def __init__(self, title: str, unit: str) -> None:
        super().__init__()
        self._title = title
        self._unit = unit
        self._map = QImage()
        self._ramp = _image(_COLOURS[None, :, :])
        self._aspect = 1.0
        self._maximum = 0.0
        self.setMinimumSize(160, 140)
        self.setAccessibleName(title)

    def display(self, values: FloatArray, aspect: float, maximum: float) -> None:
        """Set the map and its colour range."""
        normalised = values / maximum if maximum else np.zeros_like(values)
        indices = np.rint(255 * normalised[::-1]).clip(0, 255).astype(np.uint8)
        self._map = _image(_COLOURS[indices])
        self._aspect = aspect
        self._maximum = maximum
        self.update()

    @override
    def paintEvent(self, event: QPaintEvent) -> None:
        """Fit the image above its colour scale."""
        with QPainter(self) as painter:
            palette = self.palette()
            border_colour, _ = chart_line_colours(palette)
            painter.setPen(border_colour)
            painter.drawRect(self.rect().adjusted(0, 0, -1, -1))
            painter.setPen(palette.text().color())
            self.draw_chart(painter, border_colour)

    def draw_chart(
        self,
        painter: QPainter,
        frame_colour: QColor | None = None,
    ) -> None:
        """Draw the heat map, colour ramp and labels without filling the margins.

        :param painter: Active painter in chart coordinates with the desired text pen.
        :param frame_colour: Optional colour for the map outline.
        """
        if self._map.isNull():
            return

        font = painter.fontMetrics()
        line = font.height()
        area = QRectF(8, line + 12, self.width() - 16, self.height() - 2 * line - 44)
        painter.drawText(
            QRectF(area.left(), 4, area.width(), line),
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
            self._title,
        )
        width = min(area.width(), area.height() * self._aspect)
        height = width / self._aspect
        image_rect = QRectF(0, 0, width, height)
        image_rect.moveCenter(area.center())
        painter.drawImage(image_rect, self._map)
        text_pen = painter.pen()
        frame_pen = text_pen if frame_colour is None else frame_colour
        painter.setPen(frame_pen)
        painter.drawRect(image_rect)
        painter.setPen(text_pen)

        legend = QRectF(8, area.bottom() + 10, area.width(), 12)
        ramp = self._ramp if self._maximum else self._ramp.copy(0, 0, 1, 1)
        painter.drawImage(legend, ramp)
        for fraction in (0, 0.5, 1) if self._maximum else (0,):
            value = self._maximum * fraction
            label = f"{value:.3g}{self._unit}"
            x = legend.left() + legend.width() * fraction
            label_x = max(
                legend.left(),
                min(
                    x - font.horizontalAdvance(label) / 2,
                    legend.right() - font.horizontalAdvance(label),
                ),
            )
            painter.drawLine(
                QPointF(x, legend.bottom()), QPointF(x, legend.bottom() + 3)
            )
            painter.drawText(
                QPointF(label_x, legend.bottom() + 5 + font.ascent()), label
            )


class DensityTab(QWidget):
    """Show the spatial distribution over the configured grid and interval."""

    def __init__(self) -> None:
        """Create the interval summary and the two maps."""
        super().__init__()
        self._recording: RunRecording | None = None
        self._dirty = True
        self.settings = (DEFAULT_GRID_SIZE, DEFAULT_GRID_SIZE, 1, MAX_SNAPSHOTS)
        self._interval = QLabel()
        self._interval.setWordWrap(True)

        self._occupancy = _SpatialMap("Occupancy", "%")
        self._density = _SpatialMap("Mean density", " fish/BL²")
        self._maps = QWidget()
        self._maps.setBackgroundRole(QPalette.ColorRole.Base)
        self._maps.setAutoFillBackground(True)
        maps = QHBoxLayout(self._maps)
        maps.setContentsMargins(0, 0, 0, 0)
        maps.addWidget(self._occupancy, 1)
        maps.addWidget(self._density, 1)

        layout = QVBoxLayout(self)
        layout.addWidget(self._interval)
        layout.addWidget(self._maps, 1)

    def capture_charts(self) -> QPixmap:
        """Capture both maps and colour scales on a white export canvas.

        :return: Density charts at their current layout size.
        """
        if self._dirty and self._recording is not None:
            self._render_charts(self._recording)

        ratio = self._maps.devicePixelRatioF()
        image = QPixmap(self._maps.size() * ratio)
        image.setDevicePixelRatio(ratio)
        palette = chart_export_palette(self._maps.palette())
        image.fill(palette.base().color())
        with QPainter(image) as painter:
            for chart in (self._occupancy, self._density):
                painter.save()
                painter.translate(QPointF(chart.pos()))
                painter.setClipRect(chart.rect())
                painter.setFont(chart.font())
                painter.setPen(palette.text().color())
                chart.draw_chart(painter, palette.midlight().color())
                painter.restore()

        return image

    def set_recording(self, recording: RunRecording) -> None:
        """Apply the initial interval or use the full range of a replacement run."""
        if recording is self._recording:
            return

        columns, rows, start, end = self.settings
        count = len(recording.samples)
        if self._recording is not None:
            start, end = 1, count

        self._recording = recording
        self.settings = (columns, rows, min(start, count), min(end, count))
        self._refresh()

    def set_settings(self, columns: int, rows: int, start: int, end: int) -> None:
        """Apply the selected grid dimensions and one-based sample range."""
        settings = (columns, rows, start, end)
        if settings != self.settings:
            self.settings = settings
            self._refresh()

    @override
    def showEvent(self, event: QShowEvent) -> None:
        """Update the maps on first display after their inputs change."""
        super().showEvent(event)
        if self._dirty:
            self._refresh()

    def _refresh(self) -> None:
        """Refresh the visible maps or defer rendering until the tab opens."""
        self._dirty = True
        if self._recording is None or not self.isVisible():
            return

        self._render_charts(self._recording)

    def _render_charts(self, recording: RunRecording) -> None:
        """Calculate and paint the charts, including for offscreen capture."""
        columns, rows, start_sample, end_sample = self.settings
        first, last = start_sample - 1, end_sample - 1
        occupancy, density = spatial_maps(recording, first, last, columns, rows)
        config = recording.config
        aspect = config.width / config.height
        self._occupancy.display(100 * occupancy, aspect, 100)
        self._density.display(density, aspect, float(density.max()))

        start = recording.samples[first].step * config.time_step
        end = recording.samples[last].step * config.time_step
        interval = (
            f"Snapshot at {format_value(start)} s"
            if first == last
            else f"{format_value(start)}–{format_value(end)} s"
        )
        cell_width = config.width / columns
        cell_height = config.height / rows
        self._interval.setText(
            f"{interval}  ·  Equal cells {cell_width:.4g} × {cell_height:.4g} BL"
        )
        self._dirty = False
