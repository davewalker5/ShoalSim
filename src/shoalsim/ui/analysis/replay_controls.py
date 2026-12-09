"""Persistent transport controls for a recorded run."""

from typing import override

from PySide6.QtCore import QEvent, QRectF, QSignalBlocker, QSize, Qt
from PySide6.QtGui import QIcon, QPainter, QPalette
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QSlider,
    QStyle,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from shoalsim.analysis.run_analysis import format_value
from shoalsim.ui.analysis.replay import (
    PLAYBACK_SPEEDS,
    PlaybackDirection,
    ReplayController,
)

_TRANSPORT_ICON_SIZE = QSize(20, 20)
_DISABLED_ICON_OPACITY = 0.6


class _TransportButton(QToolButton):
    """Keep standard transport symbols legible against the button surface."""

    def __init__(
        self, parent: QWidget, symbol: QStyle.StandardPixmap, label: str
    ) -> None:
        """
        Create an icon-only transport button.

        :param parent: Replay control panel.
        :param symbol: Standard Qt symbol for the action.
        :param label: Action name for the tooltip and assistive technology.
        """
        super().__init__(parent)
        self._symbol = symbol
        self.setIconSize(_TRANSPORT_ICON_SIZE)
        self.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self.setToolTip(label)
        self.setAccessibleName(label)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._update_icon()

    def _update_icon(self) -> None:
        """Give enabled and disabled icons distinct colours from the palette."""
        standard = self.style().standardIcon(self._symbol)
        icon = QIcon()
        for mode, group in (
            (QIcon.Mode.Normal, QPalette.ColorGroup.Active),
            (QIcon.Mode.Disabled, QPalette.ColorGroup.Disabled),
        ):
            glyph = standard.pixmap(self.iconSize(), self.devicePixelRatioF())
            if glyph.isNull():
                continue

            colour = self.palette().color(group, QPalette.ColorRole.ButtonText)
            if mode == QIcon.Mode.Disabled:
                colour.setAlphaF(colour.alphaF() * _DISABLED_ICON_OPACITY)

            # Retain the standard symbol's outline and match the contrast of
            # button text, even when the platform supplies a muted media icon.
            with QPainter(glyph) as painter:
                painter.setCompositionMode(
                    QPainter.CompositionMode.CompositionMode_SourceIn
                )
                size = glyph.deviceIndependentSize()
                painter.fillRect(QRectF(0, 0, size.width(), size.height()), colour)

            icon.addPixmap(glyph, mode)

        self.setIcon(icon)

    @override
    def changeEvent(self, event: QEvent) -> None:
        """
        Refresh the icons when the platform style or theme changes.

        :param event: Qt widget change notification.
        """
        super().changeEvent(event)
        if event.type() in (QEvent.Type.PaletteChange, QEvent.Type.StyleChange):
            self._update_icon()


class ReplayControls(QWidget):
    """Expose the same playback commands from every analysis tab."""

    def __init__(
        self,
        replay: ReplayController,
        view_action: QWidget | None = None,
        *,
        zoom_slider: QSlider | None = None,
        group_behaviour_actions: tuple[QWidget, ...] = (),
        density_action: QWidget | None = None,
        chart_actions: tuple[QWidget, ...] = (),
    ) -> None:
        """
        Lay out the transport commands and recorded sample scrubber.

        :param replay: Shared source of playback state.
        :param view_action: Optional replay-tab action beside the speed selector.
        :param zoom_slider: Optional replay-tab viewport magnification control.
        :param group_behaviour_actions: Group Behaviour tab buttons in display order.
        :param density_action: Optional Density tab export action.
        :param chart_actions: Charts tab buttons in display order.
        """
        super().__init__()
        self._replay = replay
        icons = QStyle.StandardPixmap
        self._start = _TransportButton(
            self, icons.SP_MediaSkipBackward, "Return to Start"
        )
        self._previous = _TransportButton(self, icons.SP_ArrowLeft, "Step Back")
        self._rewind = _TransportButton(self, icons.SP_MediaSeekBackward, "Rewind")
        self._pause = _TransportButton(self, icons.SP_MediaPause, "Pause")
        self._stop = _TransportButton(self, icons.SP_MediaStop, "Stop")
        self._play = _TransportButton(self, icons.SP_MediaPlay, "Play")
        self._next = _TransportButton(self, icons.SP_ArrowRight, "Step Forward")
        self._end = _TransportButton(self, icons.SP_MediaSkipForward, "Go to End")
        self._start.clicked.connect(lambda: replay.seek(0))
        self._previous.clicked.connect(lambda: replay.step(-1))
        self._rewind.clicked.connect(lambda: replay.play(PlaybackDirection.REVERSE))
        self._pause.clicked.connect(replay.pause)
        self._stop.clicked.connect(replay.stop)
        self._play.clicked.connect(lambda: replay.play())
        self._next.clicked.connect(lambda: replay.step(1))
        self._end.clicked.connect(lambda: replay.seek(replay.count - 1))

        self._speed = QComboBox()
        for speed in PLAYBACK_SPEEDS:
            self._speed.addItem(f"{speed:g}×", speed)

        self._speed.currentIndexChanged.connect(self._change_speed)
        self._scrubber = QSlider(Qt.Orientation.Horizontal)
        self._scrubber.setAccessibleName("Recorded sample")
        self._scrubber.sliderPressed.connect(replay.pause)
        self._scrubber.valueChanged.connect(replay.seek)
        self._position = QLabel()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        buttons = QHBoxLayout()
        for button in (
            self._start,
            self._previous,
            self._rewind,
            self._pause,
            self._stop,
            self._play,
            self._next,
            self._end,
        ):
            buttons.addWidget(button)

        self._view_actions = []
        buttons.addStretch()
        if zoom_slider is not None:
            zoom_label = QLabel("Zoom")
            zoom_label.setBuddy(zoom_slider)
            buttons.addWidget(zoom_label)
            buttons.addWidget(zoom_slider, 1)
            self._view_actions.extend((zoom_label, zoom_slider))

        speed_label = QLabel("Playback speed")
        speed_label.setBuddy(self._speed)
        buttons.addWidget(speed_label)
        buttons.addWidget(self._speed)
        if view_action is not None:
            buttons.addWidget(view_action)
            self._view_actions.append(view_action)

        for action in (*group_behaviour_actions, density_action):
            if action is not None:
                buttons.addWidget(action)
                action.hide()

        self._chart_actions = chart_actions
        for action in self._chart_actions:
            buttons.addWidget(action)

        self.set_chart_actions_visible(False)
        self.set_view_actions_visible(False)

        layout.addLayout(buttons)
        layout.addWidget(self._scrubber)
        layout.addWidget(self._position)
        replay.changed.connect(self._refresh)
        self._refresh()

    def set_view_actions_visible(self, visible: bool) -> None:
        """Show or hide controls specific to the replay viewport."""
        for control in self._view_actions:
            control.setVisible(visible)

    def set_chart_actions_visible(self, visible: bool) -> None:
        """Show or hide the Charts tab buttons beside playback speed.

        :param visible: Whether the Charts tab is active.
        """
        for action in self._chart_actions:
            action.setVisible(visible)

    def _change_speed(self, index: int) -> None:
        """
        Apply the selected ratio of simulation time to elapsed wall time.

        :param index: Selected playback rate option.
        """
        self._replay.set_speed(self._speed.itemData(index))

    def _refresh(self) -> None:
        """Reflect replay position without treating playback as a scrub gesture."""
        replay = self._replay
        index = replay.index
        self.setEnabled(index is not None)
        sample = replay.sample
        if index is None or sample is None:
            self._position.setText("No recorded sample")
            return

        has_previous = index > 0
        has_next = index < replay.count - 1
        playing = replay.direction != PlaybackDirection.PAUSED
        self._start.setEnabled(has_previous or playing)
        self._previous.setEnabled(has_previous)
        self._rewind.setEnabled(
            has_previous and replay.direction != PlaybackDirection.REVERSE
        )
        self._pause.setEnabled(playing)
        self._stop.setEnabled(has_previous or playing)
        self._play.setEnabled(
            has_next and replay.direction != PlaybackDirection.FORWARD
        )
        self._next.setEnabled(has_next)
        self._end.setEnabled(has_next or playing)
        self._scrubber.setEnabled(replay.count > 1)
        self._speed.setEnabled(replay.count > 1)
        with QSignalBlocker(self._scrubber), QSignalBlocker(self._speed):
            self._scrubber.setRange(0, replay.count - 1)
            self._scrubber.setValue(index)
            self._speed.setCurrentIndex(self._speed.findData(replay.speed))

        self._position.setText(
            f"Time {format_value(replay.time)} s"
            f" · Duration {format_value(replay.duration)} s"
            f" · Sample {index + 1:,} of {replay.count:,} · Step {sample.step:,}"
        )
