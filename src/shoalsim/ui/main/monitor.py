"""Compact live views of population measurements."""

from typing import override

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QPainter, QPaintEvent, QPalette, QPen
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from shoalsim.analysis.measurement import Measurements


class _MetricCard(QFrame):
    """Display a metric label, current reading and interpretation."""

    def __init__(self, title: str, tooltip: str) -> None:
        """
        Build a palette-aware readout.

        :param title: Metric label.
        :param tooltip: Explanation of the measured value.
        """
        super().__init__()
        self.setObjectName("metricCard")
        self.setToolTip(tooltip)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setMinimumWidth(86)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(3)
        label = QLabel(title)
        label.setForegroundRole(QPalette.ColorRole.Text)
        label.setWordWrap(True)
        label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        layout.addWidget(label, 1)
        self.value = QLabel()
        self.value.setForegroundRole(QPalette.ColorRole.Text)
        font = self.value.font()
        font.setBold(True)
        font.setPointSizeF(font.pointSizeF() * 1.25)
        self.value.setFont(font)
        self.value.setMinimumHeight(self.value.fontMetrics().height())
        layout.addWidget(self.value)

    @override
    def paintEvent(self, event: QPaintEvent) -> None:
        """Read the current theme's card colour whenever the card is painted."""
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            palette = self.palette()
            border = palette.text().color()
            border.setAlphaF(0.4)
            painter.setPen(QPen(border, 1))
            painter.setBrush(palette.base())
            painter.drawRoundedRect(
                QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 8, 8
            )

    def display(self, value: float | int | None, decimals: int, unit: str = "") -> None:
        """
        Show a reading or an em dash for an unavailable measurement.

        :param value: Current measurement.
        :param decimals: Number of decimal places to display.
        :param unit: Optional unit suffix.
        """
        reading = "—" if value is None else f"{value:.{decimals}f}"
        self.value.setText(f"{reading} {unit}".rstrip())


class LiveMonitor(QWidget):
    """Display a row of live behavioural metrics."""

    def __init__(self) -> None:
        """Build the six cards in a single horizontal row."""
        super().__init__()
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        self._polarisation = _MetricCard(
            "Polarisation", "Directional agreement across the fish, from 0 to 1."
        )
        self._rotation = _MetricCard(
            "Rotational order",
            "Coherent circulation around the group centre, from 0 to 1. "
            "Unavailable if there is no usable centre or tangent.",
        )
        self._spacing = _MetricCard(
            "Mean nearest-neighbour distance",
            "Mean distance from each fish to its nearest neighbour in body lengths.",
        )
        self._spread = _MetricCard(
            "Radius of gyration",
            "Root mean square distance from the group centre in body lengths.",
        )
        self._speed = _MetricCard(
            "Mean speed",
            "Mean swimming speed in body lengths per second. "
            "The current model uses the configured constant speed.",
        )
        self._encounters = _MetricCard(
            "Close encounters", "Distinct pairs closer than the encounter threshold."
        )
        self._encounter_tooltip = self._encounters.toolTip()
        self._cards = (
            self._polarisation,
            self._rotation,
            self._spacing,
            self._spread,
            self._speed,
            self._encounters,
        )
        for card in self._cards:
            row.addWidget(card, 1)

        self._displayed: Measurements | None = None

    def display(self, measurements: Measurements | None) -> None:
        """
        Refresh the row when a new measurement sample is published.

        :param measurements: Most recent measurements, or None to clear the row.
        """
        if measurements is self._displayed:
            return

        self._displayed = measurements
        if measurements is None:
            for card in self._cards:
                card.value.clear()

            self._encounters.setToolTip(self._encounter_tooltip)
            return

        self._polarisation.display(measurements.polarisation, 3)
        self._rotation.display(measurements.rotational_order, 3)
        self._spacing.display(measurements.mean_nearest_neighbour_distance, 2, "BL")
        self._spread.display(measurements.radius_of_gyration, 2, "BL")
        self._speed.display(measurements.mean_speed, 2, "BL/s")
        self._encounters.display(measurements.close_encounters, 0, "pairs")
        self._encounters.setToolTip(
            f"Distinct pairs closer than {measurements.encounter_distance:g} BL."
        )
