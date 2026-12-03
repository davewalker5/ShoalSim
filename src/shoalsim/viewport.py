"""Aspect-preserving Qt painting for model snapshots."""

from time import perf_counter
from typing import override

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPaintEvent, QPen
from PySide6.QtWidgets import QWidget

from shoalsim.configuration import Configuration
from shoalsim.state import Snapshot

BACKGROUND = QColor("#10242e")
DOMAIN = QColor("#163642")
BOUNDARY = QColor("#52747e")
FISH = QColor("#8ddacc")
LABEL = QColor("#d2e8e8")
VIEW_MARGIN = 16
DISPLAY_RATES = (30, 60)


def _fish_glyph() -> QPainterPath:
    """
    Draw a rounded fish with a forked tail and an eye cutout.

    :return: A reusable unit-scale path facing along positive x.
    """
    glyph = QPainterPath()
    glyph.moveTo(1.0, 0.0)
    glyph.cubicTo(0.65, -0.62, -0.07, -0.57, -0.52, -0.14)
    glyph.lineTo(-1.0, -0.48)
    glyph.lineTo(-0.84, 0.0)
    glyph.lineTo(-1.0, 0.48)
    glyph.lineTo(-0.52, 0.14)
    glyph.cubicTo(-0.07, 0.57, 0.65, 0.62, 1.0, 0.0)
    glyph.closeSubpath()
    glyph.addEllipse(QPointF(0.54, -0.12), 0.11, 0.11)
    return glyph


FISH_GLYPH = _fish_glyph()


class Viewport(QWidget):
    """Paint the latest coherent snapshot and count painted live frames."""

    rate_changed = Signal()

    def __init__(self, config: Configuration | None, snapshot: Snapshot | None) -> None:
        """
        Initialise the display.

        :param config: Active domain settings, or None for an empty viewport.
        :param snapshot: Initial model state, or None before a recording is loaded.
        """
        super().__init__()
        self.setMinimumSize(240, 180)
        self._config = config
        self._snapshot = snapshot
        self._running = False
        self._frame_count = 0
        self._rate_start = perf_counter()
        self._render_rate: float | None = None
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.timeout.connect(self._request_repaint)
        self.set_display_rate(DISPLAY_RATES[-1])

    def _request_repaint(self) -> None:
        """Request a frame using the no-argument Qt update overload."""
        self.update()

    @property
    def render_rate(self) -> float | None:
        """Return the most recent live render rate in frames per second."""
        return self._render_rate

    def set_display_rate(self, frames_per_second: int) -> None:
        """
        Set the target painting cadence independently of the model.

        :param frames_per_second: A supported display rate.
        :raises ValueError: The rate is unsupported.
        """
        if frames_per_second not in DISPLAY_RATES:
            raise ValueError("Choose a supported display rate.")

        self._timer.setInterval(round(1000 / frames_per_second))

    def display(self, config: Configuration, snapshot: Snapshot, running: bool) -> None:
        """
        Store a coherent frame for the next paint event.

        :param config: Active domain settings.
        :param snapshot: Latest complete model step.
        :param running: Whether timed playback is active.
        """
        if running != self._running:
            self._frame_count = 0
            self._rate_start = perf_counter()
            self._render_rate = None
            if running:
                self._timer.start()
            else:
                self._timer.stop()

        self._running = running
        self._config = config
        self._snapshot = snapshot
        if not running:
            self.update()

    def _draw_scale(self, painter: QPainter, domain: QRectF, scale: float) -> None:
        """
        Draw a scale bar sized to the current domain.

        :param painter: Active widget painter.
        :param domain: Domain rectangle in pixels.
        :param scale: Pixels per body length.
        """
        length = min(10.0, self._config.width / 4)
        origin = domain.bottomLeft() + QPointF(8, 16)
        painter.setPen(LABEL)
        painter.drawLine(origin, origin + QPointF(length * scale, 0))
        painter.drawText(origin + QPointF(length * scale + 6, 4), f"{length:g} BL")

    def _domain_geometry(self) -> tuple[QRectF, float]:
        """
        Fit the domain using a single scale for both axes.

        :return: Domain rectangle and pixels per body length.
        """
        scale = min(
            (self.width() - 2 * VIEW_MARGIN) / self._config.width,
            (self.height() - 3 * VIEW_MARGIN) / self._config.height,
        )
        width = self._config.width * scale
        height = self._config.height * scale
        return QRectF(
            (self.width() - width) / 2, (self.height() - height) / 2 - 8, width, height
        ), scale

    @override
    def paintEvent(self, event: QPaintEvent) -> None:
        """
        Paint the domain, directional glyphs and scale.

        :param event: Qt paint event.
        """
        painter = QPainter(self)
        painter.fillRect(event.rect(), BACKGROUND)
        if self._config is None or self._snapshot is None:
            return

        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        domain, scale = self._domain_geometry()
        painter.setPen(QPen(BOUNDARY))
        painter.setBrush(DOMAIN)
        painter.drawRect(domain)
        painter.save()
        painter.setClipRect(domain)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(FISH)
        glyph_size = max(2.5, min(8, scale))
        for (x, y), heading in zip(
            self._snapshot.positions, np.rad2deg(self._snapshot.headings)
        ):
            painter.save()
            # Qt screen coordinates are y-down, unlike the model.
            painter.translate(domain.left() + x * scale, domain.bottom() - y * scale)
            painter.rotate(-heading)
            painter.scale(glyph_size, glyph_size)
            painter.drawPath(FISH_GLYPH)
            painter.restore()

        painter.restore()
        self._draw_scale(painter, domain, scale)
        painter.end()
        if self._running:
            self._frame_count += 1
            now = perf_counter()
            elapsed = now - self._rate_start
            if elapsed >= 1:
                self._render_rate = self._frame_count / elapsed
                self._frame_count = 0
                self._rate_start = now
                self.rate_changed.emit()
