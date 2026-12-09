"""Aspect-preserving Qt painting for model snapshots."""

from itertools import product
from math import degrees, floor, log10
from time import perf_counter
from typing import override

import numpy as np
from PySide6.QtCore import QLineF, QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPaintEvent,
    QPalette,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import QWidget

from shoalsim.analysis.measurement import group_centre, heading_vectors
from shoalsim.model.configuration import Boundary, Configuration
from shoalsim.model.spatial import SpatialGroups
from shoalsim.model.spatial import group_label as group_label
from shoalsim.model.state import Snapshot

DOMAIN = QColor("#163642")
BOUNDARY = QColor("#52747e")
FISH = QColor("#8ddacc")
PREDATOR = QColor("#ff5656")
PREDATOR_GLYPH_SCALE = 1.5
GROUP_HUE_STEP = 137
GROUP_OUTLINE_PADDING = 2.0
GROUP_DIRECTION_LENGTH = 48.0
MIN_GROUP_DIRECTION_AGREEMENT = 0.1
VIEW_MARGIN = 16
DISPLAY_RATES = (30, 60)


def group_colour(component_id: int) -> QColor:
    """
    Give the group an outline and label colour shared with the analysis table.

    :param component_id: Zero-based group identifier.
    :return: Bright colour distinguishable against the replay domain.
    """
    return QColor.fromHsv((component_id * GROUP_HUE_STEP) % 360, 135, 255)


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

    def __init__(
        self,
        config: Configuration | None,
        snapshot: Snapshot | None,
    ) -> None:
        """
        Initialise the display.

        :param config: Active domain settings, or None for an empty viewport.
        :param snapshot: Initial model state, or None before a recording is loaded.
        """
        super().__init__()
        self.setMinimumSize(240, 180)
        self._scene_palette = QPalette()
        self._scene_palette.setColor(QPalette.ColorRole.Base, DOMAIN)
        self._scene_palette.setColor(QPalette.ColorRole.Midlight, BOUNDARY)
        self._scene_palette.setColor(QPalette.ColorRole.Highlight, FISH)
        self._config = config
        self._snapshot = snapshot
        self._history: tuple[Snapshot, ...] = ()
        self._scale_caption = ""
        self._groups: SpatialGroups | None = None
        self._group_boundaries_visible = True
        self._group_identifiers_visible = True
        self._group_centres_visible = False
        self._neighbour_connectivity_visible = False
        self._zoom = 1.0
        self._pan = QPointF()
        self._drag_position: QPointF | None = None
        self._group_outlines: dict[int, QPainterPath] | None = None
        self._outline_domain = QRectF()
        self._running = False
        self._frame_count = 0
        self._rate_start = perf_counter()
        self._render_rate: float | None = None
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.timeout.connect(self._request_repaint)
        self.set_display_rate(DISPLAY_RATES[-1])

    def capture_frame(
        self, size: QSize, palette: QPalette, scale_caption: str = ""
    ) -> QPixmap:
        """Render the current frame, overlays and camera on a separate canvas."""
        view = Viewport(self._config, self._snapshot)
        view.setFont(self.font())
        view._scene_palette = QPalette(palette)
        canvas_palette = QPalette(palette)
        canvas_palette.setColor(QPalette.ColorRole.Window, palette.base().color())
        canvas_palette.setColor(QPalette.ColorRole.WindowText, palette.text().color())
        view.setPalette(canvas_palette)
        view._scene_palette.setColor(QPalette.ColorRole.Base, DOMAIN)
        view._history = self._history
        view._scale_caption = scale_caption
        view._groups = self._groups
        view._group_boundaries_visible = self._group_boundaries_visible
        view._group_identifiers_visible = self._group_identifiers_visible
        view._group_centres_visible = self._group_centres_visible
        view._neighbour_connectivity_visible = self._neighbour_connectivity_visible
        view._zoom = self._zoom
        view._pan = self._pan
        view.resize(size)

        image = QPixmap(size)
        image.fill(palette.base().color())
        view.render(image)
        return image

    def _request_repaint(self) -> None:
        """Request a frame using the no-argument Qt update overload."""
        self.update()

    def set_group_boundaries_visible(self, visible: bool) -> None:
        """Show or hide the group outlines."""
        self._group_boundaries_visible = visible
        self.update()

    def set_group_identifiers_visible(self, visible: bool) -> None:
        """Show or hide the group labels."""
        self._group_identifiers_visible = visible
        self.update()

    def set_group_centres_visible(self, visible: bool) -> None:
        """Show or hide the group centres, directions and readings."""
        self._group_centres_visible = visible
        self.update()

    def set_neighbour_connectivity_visible(self, visible: bool) -> None:
        """Show or hide direct links between neighbouring fish."""
        self._neighbour_connectivity_visible = visible
        self.update()

    def set_zoom(self, factor: float) -> None:
        """Magnify the scene relative to its fitted size."""
        self._zoom = max(1.0, factor)
        if self._zoom == 1.0:
            self._pan = QPointF()
            self._drag_position = None
            self.unsetCursor()
        elif self._drag_position is None:
            self.setCursor(Qt.CursorShape.OpenHandCursor)

        self.update()

    @override
    def mousePressEvent(self, event: QMouseEvent) -> None:
        """Begin panning on a left-button press in the zoomed viewport."""
        if (
            event.button() == Qt.MouseButton.LeftButton
            and self._zoom > 1.0
            and self._config is not None
            and self._view_area().contains(event.position())
        ):
            self._drag_position = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return

        super().mousePressEvent(event)

    @override
    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        """Translate the visible domain with the pointer, within its pan limits."""
        if self._drag_position is None:
            super().mouseMoveEvent(event)
            return

        domain, scale = self._domain_geometry()
        offset = domain.center() - self._view_area().center()
        delta = event.position() - self._drag_position
        self._pan = (offset + delta) / scale
        self._drag_position = event.position()
        self.update()
        event.accept()

    @override
    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        """Finish panning and restore the open-hand cursor."""
        if (
            self._drag_position is not None
            and event.button() == Qt.MouseButton.LeftButton
        ):
            self._drag_position = None
            self.setCursor(Qt.CursorShape.OpenHandCursor)
            event.accept()
            return

        super().mouseReleaseEvent(event)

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

    def display(
        self,
        config: Configuration,
        snapshot: Snapshot,
        running: bool,
        *,
        groups: SpatialGroups | None = None,
        history: tuple[Snapshot, ...] = (),
    ) -> None:
        """
        Store a coherent frame for the next paint event.

        :param config: Active domain settings.
        :param snapshot: Latest complete model step.
        :param running: Whether timed playback is active.
        :param groups: Optional connectivity for this snapshot, drawn during replay.
        :param history: Recorded samples in the visible trajectory interval.
        """
        if running != self._running:
            self._frame_count = 0
            self._rate_start = perf_counter()
            self._render_rate = None
            if running:
                self._timer.start()
            else:
                self._timer.stop()

        if (
            snapshot is not self._snapshot
            or config != self._config
            or groups is not self._groups
        ):
            self._group_outlines = None

        self._groups = groups
        self._history = history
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
        if self._zoom > 1.0:
            domain = domain.intersected(self._view_area())
            max_length = domain.width() / (3 * scale)
            if length > max_length:
                unit = 10.0 ** floor(log10(max_length))
                length = max(
                    step * unit for step in (0.5, 1, 2, 5) if step * unit <= max_length
                )

        origin = domain.bottomLeft() + QPointF(8, 16)
        painter.setPen(self.palette().windowText().color())
        painter.drawLine(origin, origin + QPointF(length * scale, 0))
        label_position = origin + QPointF(length * scale + 6, 4)
        label = f"{length:g} BL"
        painter.drawText(label_position, label)
        if self._scale_caption:
            offset = painter.fontMetrics().horizontalAdvance(label) + 24
            painter.drawText(label_position + QPointF(offset, 0), self._scale_caption)

    def _view_area(self) -> QRectF:
        """Reserve gutters around the scene and space for its scale bar."""
        return QRectF(
            VIEW_MARGIN,
            VIEW_MARGIN - 8,
            self.width() - 2 * VIEW_MARGIN,
            self.height() - 3 * VIEW_MARGIN,
        )

    def _domain_geometry(self) -> tuple[QRectF, float]:
        """
        Position the zoomed domain using a single scale for both axes.

        :return: Domain rectangle and pixels per body length.
        """
        area = self._view_area()
        scale = self._zoom * min(
            area.width() / self._config.width, area.height() / self._config.height
        )
        width = self._config.width * scale
        height = self._config.height * scale
        max_x = max(0.0, (width - area.width()) / 2)
        max_y = max(0.0, (height - area.height()) / 2)
        x = max(-max_x, min(max_x, self._pan.x() * scale))
        y = max(-max_y, min(max_y, self._pan.y() * scale))
        centre = area.center() + QPointF(x, y)
        return QRectF(
            centre.x() - width / 2, centre.y() - height / 2, width, height
        ), scale

    def _build_group_outlines(
        self, groups: SpatialGroups, domain: QRectF, scale: float, glyph_size: float
    ) -> dict[int, QPainterPath]:
        """
        Trace the extent of each multi-fish group in viewport coordinates.

        :param domain: Arena rectangle in pixels.
        :param scale: Pixels per body length.
        :param glyph_size: Radius used to scale fish glyphs in pixels.
        :param groups: Connectivity for the snapshot being painted.
        :return: Outline by component ID, including visible periodic copies.
        """
        periodic = self._config.boundary is Boundary.PERIODIC

        # Overlapping discs join connected fish, even in pairs or straight
        # chains. Extra clearance keeps the dotted outline outside the glyphs.
        radius = max(groups.settings.group_distance * scale / 2, glyph_size)
        radius += GROUP_OUTLINE_PADDING
        visible_centres = domain.adjusted(-radius, -radius, radius, radius)
        x_shifts = (-domain.width(), 0.0, domain.width()) if periodic else (0.0,)
        y_shifts = (-domain.height(), 0.0, domain.height()) if periodic else (0.0,)
        shifts = tuple(product(x_shifts, y_shifts))
        outlines = {}
        for component_id, members in enumerate(groups.components):
            if len(members) < 2:
                continue

            extent = QPainterPath()
            extent.setFillRule(Qt.FillRule.WindingFill)
            for fish in members:
                x, y = self._snapshot.positions[fish]
                centre_x = domain.left() + x * scale
                centre_y = domain.bottom() - y * scale

                # Let the same outline continue on the opposite edge instead
                # of drawing a bridge through the middle of the arena.
                for shift_x, shift_y in shifts:
                    centre = QPointF(centre_x + shift_x, centre_y + shift_y)
                    if visible_centres.contains(centre):
                        extent.addEllipse(centre, radius, radius)

            outlines[component_id] = extent.simplified()

        return outlines

    def _draw_group_outlines(
        self,
        painter: QPainter,
        groups: SpatialGroups,
        domain: QRectF,
        scale: float,
        glyph_size: float,
    ) -> None:
        """
        Draw dotted extents for the current frame and viewport size.

        :param painter: Active painter clipped to the arena.
        :param groups: Connectivity for the snapshot being painted.
        :param domain: Arena rectangle in pixels.
        :param scale: Pixels per body length.
        :param glyph_size: Radius used to scale fish glyphs in pixels.
        """
        if self._group_outlines is None or domain != self._outline_domain:
            self._group_outlines = self._build_group_outlines(
                groups, domain, scale, glyph_size
            )
            self._outline_domain = domain

        painter.setBrush(Qt.BrushStyle.NoBrush)
        for component_id, outline in self._group_outlines.items():
            painter.setPen(
                QPen(
                    group_colour(groups.display_id(component_id)),
                    1.5,
                    Qt.PenStyle.DotLine,
                )
            )
            painter.drawPath(outline)

    def _draw_neighbour_connections(
        self, painter: QPainter, groups: SpatialGroups, domain: QRectF, scale: float
    ) -> None:
        """Draw direct group links using the shortest periodic displacement."""
        if not groups.connections:
            return

        first, second = np.asarray(groups.connections).T
        positions = self._snapshot.positions
        arena_size = np.array([self._config.width, self._config.height])
        if self._config.boundary is Boundary.PERIODIC:
            wraps = np.rint((positions[second] - positions[first]) / arena_size)
        else:
            wraps = np.zeros((len(first), 2))

        screen_positions = positions * np.array([scale, -scale]) + (
            domain.left(),
            domain.bottom(),
        )
        screen_wraps = wraps * np.array([domain.width(), -domain.height()])
        paths: dict[int, QPainterPath] = {}
        for source, target, (wrap_x, wrap_y) in zip(first, second, screen_wraps):
            component_id = groups.membership[source]
            if component_id not in paths:
                paths[component_id] = QPainterPath()

            path = paths[component_id]
            start = QPointF(*screen_positions[source])
            end = QPointF(*screen_positions[target]) - QPointF(wrap_x, wrap_y)
            # Let the arena clip each segment. A corner crossing can also
            # leave a visible segment along one of the adjacent edges.
            x_shifts = (0.0, wrap_x) if wrap_x else (0.0,)
            y_shifts = (0.0, wrap_y) if wrap_y else (0.0,)
            for shift_x, shift_y in product(x_shifts, y_shifts):
                shift = QPointF(shift_x, shift_y)
                path.moveTo(start + shift)
                path.lineTo(end + shift)

        painter.setBrush(Qt.BrushStyle.NoBrush)
        for component_id, path in paths.items():
            colour = group_colour(groups.display_id(component_id))
            colour.setAlpha(165)
            painter.setPen(QPen(colour, 1.0))
            painter.drawPath(path)

    def _draw_trajectories(
        self, painter: QPainter, domain: QRectF, scale: float
    ) -> None:
        """Draw recorded positions and join successive positions of each fish."""
        colour = self._scene_palette.highlight().color()
        colour.setAlpha(95)
        line_pen = QPen(colour, 1.0)
        colour.setAlpha(205)
        point_pen = QPen(colour, 3.0)
        point_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        periodic = self._config.boundary is Boundary.PERIODIC
        half_extent = np.array([self._config.width, self._config.height]) / 2
        # Batch Qt primitives to keep long lookbacks bounded. Include the
        # preceding sample in each batch to keep the adjoining links intact.
        for offset in range(0, len(self._history), 64):
            first = max(0, offset - 1)
            batch = self._history[first : offset + 64]
            positions = np.stack([sample.positions for sample in batch])
            points = positions * (scale, -scale) + (domain.left(), domain.bottom())
            starts, ends = points[:-1], points[1:]
            if periodic:
                # Leave a gap at a seam and draw only the recorded endpoints.
                connected = np.all(
                    np.abs(np.diff(positions, axis=0)) < half_extent, axis=2
                )
                starts, ends = starts[connected], ends[connected]

            painter.setPen(line_pen)
            painter.drawLines(
                [
                    QLineF(QPointF(*start), QPointF(*end))
                    for start, end in zip(starts.reshape(-1, 2), ends.reshape(-1, 2))
                ]
            )
            painter.setPen(point_pen)
            painter.drawPoints(
                [QPointF(*point) for point in points[offset - first :].reshape(-1, 2)]
            )

    def _draw_group_labels(
        self, painter: QPainter, groups: SpatialGroups, domain: QRectF, scale: float
    ) -> None:
        """
        Label each group beside its lowest-index member, inside the arena.

        :param painter: Active painter clipped to the arena.
        :param groups: Connectivity for the snapshot being painted.
        :param domain: Arena rectangle in pixels.
        :param scale: Pixels per body length.
        """
        font = painter.fontMetrics()
        for component_id, members in enumerate(groups.components):
            if len(members) < 2:
                continue

            label = group_label(groups.display_id(component_id))
            x, y = self._snapshot.positions[members[0]]
            left = domain.left() + x * scale + GROUP_OUTLINE_PADDING
            baseline = domain.bottom() - y * scale - GROUP_OUTLINE_PADDING
            left = min(left, domain.right() - font.horizontalAdvance(label))
            baseline = max(baseline, domain.top() + font.ascent())
            background = QRectF(
                left,
                baseline - font.ascent(),
                font.horizontalAdvance(label),
                font.height(),
            )
            painter.fillRect(background, self._scene_palette.base())
            painter.setPen(group_colour(groups.display_id(component_id)))
            painter.drawText(QPointF(left, baseline), label)

    def _draw_group_centres(
        self, painter: QPainter, groups: SpatialGroups, domain: QRectF, scale: float
    ) -> None:
        """Draw defined centres, resultant headings and readings in group colours."""
        periodic = self._config.boundary is Boundary.PERIODIC
        arena_size = np.array([self._config.width, self._config.height])
        x_shifts = (-domain.width(), 0.0, domain.width()) if periodic else (0.0,)
        y_shifts = (-domain.height(), 0.0, domain.height()) if periodic else (0.0,)
        shifts = tuple(product(x_shifts, y_shifts))
        font = painter.fontMetrics()
        for component_id, members in enumerate(groups.components):
            if len(members) < 2:
                continue

            indices = list(members)
            centre = group_centre(
                self._snapshot.positions[indices], arena_size if periodic else None
            )
            if centre is None:
                continue

            x, y = centre
            origin = QPointF(domain.left() + x * scale, domain.bottom() - y * scale)
            dx, dy = heading_vectors(self._snapshot.headings[indices]).mean(axis=0)
            polarisation = min(1.0, float(np.hypot(dx, dy)))
            colour = group_colour(groups.display_id(component_id))
            painter.setPen(QPen(colour, 1.5))
            painter.setBrush(self._scene_palette.base())
            for shift_x, shift_y in shifts:
                anchor = origin + QPointF(shift_x, shift_y)
                if polarisation >= MIN_GROUP_DIRECTION_AGREEMENT:
                    vector = QPointF(dx, -dy) * GROUP_DIRECTION_LENGTH
                    tip = anchor + vector
                    # Scale the arrowhead with the shaft for short resultants.
                    back = vector * min(
                        0.35, 7.0 / (polarisation * GROUP_DIRECTION_LENGTH)
                    )
                    side = QPointF(-back.y(), back.x()) * 0.5
                    painter.drawLine(anchor, tip)
                    painter.drawLine(tip, tip - back + side)
                    painter.drawLine(tip, tip - back - side)

                painter.drawEllipse(anchor, 3.5, 3.5)

            reading = f"N={len(members)}  P={polarisation:.2f}"
            width = font.horizontalAdvance(reading)
            left = max(domain.left(), min(origin.x() + 6, domain.right() - width))
            baseline = min(
                domain.bottom() - font.descent(), origin.y() + font.height() + 5
            )
            painter.fillRect(
                QRectF(left, baseline - font.ascent(), width, font.height()),
                self._scene_palette.base(),
            )
            painter.setPen(colour)
            painter.drawText(QPointF(left, baseline), reading)

    @override
    def paintEvent(self, event: QPaintEvent) -> None:
        """
        Paint the domain, directional glyphs and scale.

        :param event: Qt paint event.
        """
        painter = QPainter(self)
        painter.fillRect(event.rect(), self.palette().window())
        if self._config is None or self._snapshot is None:
            return

        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        domain, scale = self._domain_geometry()
        painter.save()
        if self._zoom > 1.0:
            painter.setClipRect(self._view_area())

        painter.setPen(QPen(self._scene_palette.midlight().color()))
        painter.setBrush(self._scene_palette.base())
        painter.drawRect(domain)
        painter.setClipRect(domain, Qt.ClipOperation.IntersectClip)
        glyph_size = self._zoom * max(2.5, min(8, scale / self._zoom))
        if self._history:
            self._draw_trajectories(painter, domain, scale)

        if self._groups is not None and self._group_boundaries_visible:
            self._draw_group_outlines(painter, self._groups, domain, scale, glyph_size)

        if self._groups is not None and self._neighbour_connectivity_visible:
            self._draw_neighbour_connections(painter, self._groups, domain, scale)

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(self._scene_palette.highlight())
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

        predator = self._snapshot.predator
        if predator is not None:
            x, y = predator.position
            painter.save()
            painter.setBrush(PREDATOR)
            painter.translate(domain.left() + x * scale, domain.bottom() - y * scale)
            painter.rotate(-degrees(predator.heading))
            size = glyph_size * PREDATOR_GLYPH_SCALE
            painter.scale(size, size)
            painter.drawPath(FISH_GLYPH)
            painter.restore()

        if self._groups is not None and self._group_centres_visible:
            self._draw_group_centres(painter, self._groups, domain, scale)

        if self._groups is not None and self._group_identifiers_visible:
            self._draw_group_labels(painter, self._groups, domain, scale)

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
