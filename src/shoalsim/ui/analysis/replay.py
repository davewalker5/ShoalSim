"""Navigate recorded snapshots on a clock independent of rendering."""

from bisect import bisect_left, bisect_right
from collections.abc import Callable
from enum import IntEnum
from itertools import pairwise
from math import floor, inf, isfinite, nextafter
from time import monotonic

from PySide6.QtCore import QObject, Qt, QTimer, Signal

from shoalsim.model.state import Snapshot
from shoalsim.persistence.recording import RunRecording

PLAYBACK_SPEEDS = (0.25, 0.5, 1.0, 2.0, 4.0)
_REFRESH_INTERVAL_MS = 16


class PlaybackDirection(IntEnum):
    """Direction of travel through recorded simulation time."""

    REVERSE = -1
    PAUSED = 0
    FORWARD = 1


class ReplayController(QObject):
    """Own the selected sample and publish changes to all replay views."""

    changed = Signal()

    def __init__(
        self, parent: QObject | None = None, *, clock: Callable[[], float] = monotonic
    ) -> None:
        """
        Initialise an empty replay at normal speed.

        :param parent: Qt owner of the controller.
        :param clock: Monotonic wall-clock time in seconds.
        """
        super().__init__(parent)
        self._clock = clock
        self._recording: RunRecording | None = None
        self._times: tuple[float, ...] = ()
        self._index: int | None = None
        self._direction = PlaybackDirection.PAUSED
        self._speed = 1.0
        self._anchor_time = 0.0
        self._anchor_clock = 0.0
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.setInterval(_REFRESH_INTERVAL_MS)
        self._timer.timeout.connect(self.advance)

    @property
    def recording(self) -> RunRecording | None:
        """Return the recording shared with the analytical views."""
        return self._recording

    @property
    def index(self) -> int | None:
        """Return the selected zero-based sample index, if available."""
        return self._index

    @property
    def sample(self) -> Snapshot | None:
        """Return the original snapshot at the selected index."""
        if self._recording is None or self._index is None:
            return None

        return self._recording.samples[self._index]

    def recent_samples(self, duration: float) -> tuple[Snapshot, ...]:
        """Return recorded samples in the lookback window, including the current one."""
        if self._recording is None or self._index is None:
            return ()

        samples = self._recording.samples
        steps = floor(nextafter(duration / self._recording.config.time_step, inf))
        first = bisect_left(
            samples,
            samples[self._index].step - steps,
            hi=self._index,
            key=lambda sample: sample.step,
        )
        return samples[first : self._index + 1]

    @property
    def time(self) -> float | None:
        """Return the selected recorded simulation time in seconds."""
        return None if self._index is None else self._times[self._index]

    @property
    def count(self) -> int:
        """Return the number of recorded positions available for navigation."""
        return len(self._times)

    @property
    def duration(self) -> float:
        """Return the elapsed simulation seconds covered by the recording."""
        return self._times[-1] - self._times[0] if self._times else 0.0

    @property
    def direction(self) -> PlaybackDirection:
        """Return whether replay is paused or travelling in either direction."""
        return self._direction

    @property
    def speed(self) -> float:
        """Return the ratio of simulation time to wall-clock time."""
        return self._speed

    def load(self, recording: RunRecording) -> None:
        """
        Select the first snapshot of a replacement recording and pause.

        :param recording: Recording whose snapshots will be replayed.
        :raises ValueError: Recorded times are non-finite or fail to increase.
        """
        times = tuple(
            sample.step * recording.config.time_step for sample in recording.samples
        )
        if any(not isfinite(time) for time in times) or any(
            left >= right for left, right in pairwise(times)
        ):
            raise ValueError("Replay requires increasing, finite sample times.")

        self._halt()
        self._recording = recording
        self._times = times
        self._index = 0 if times else None
        self._speed = 1.0
        self.changed.emit()

    def _halt(self) -> None:
        """Stop the playback clock while retaining the selected observation."""
        self._timer.stop()
        self._direction = PlaybackDirection.PAUSED

    def pause(self) -> None:
        """Hold the currently displayed snapshot."""
        if self._direction != PlaybackDirection.PAUSED:
            self._halt()
            self.changed.emit()

    def stop(self) -> None:
        """End playback and return to the start of the recording."""
        self.seek(0)

    def play(self, direction: PlaybackDirection = PlaybackDirection.FORWARD) -> None:
        """
        Start playback in the requested direction from the selected observation.

        :param direction: Direction in which to replay the recording.
        :raises ValueError: The direction is unsupported.
        """
        direction = PlaybackDirection(direction)
        if direction == PlaybackDirection.PAUSED:
            self.pause()
            return

        index = self._index
        if index is None or not 0 <= index + direction < self.count:
            self.pause()
            return

        if direction == self._direction:
            return

        self._anchor_time = self._times[index]
        self._anchor_clock = self._clock()
        self._direction = direction
        self._timer.start()
        self.changed.emit()

    def seek(self, index: int) -> None:
        """
        Pause at a recorded sample, clamping requests to the recording bounds.

        :param index: Zero-based position in the recording.
        """
        if not self._times:
            return

        self._halt()
        self._index = max(0, min(index, self.count - 1))
        self.changed.emit()

    def seek_time(self, time: float) -> None:
        """
        Pause at the closest recorded observation, preferring earlier ties.

        :param time: Requested simulation time in seconds.
        :raises ValueError: The requested time is non-finite.
        """
        if not isfinite(time):
            raise ValueError("A finite simulation time is required.")

        if not self._times:
            return

        after = min(self.count - 1, bisect_left(self._times, time))
        before = max(0, after - 1)
        nearest = min((before, after), key=lambda index: abs(self._times[index] - time))
        self.seek(nearest)

    def step(self, offset: int) -> None:
        """
        Pause and move relative to the currently selected observation.

        :param offset: Signed number of recorded samples to move.
        """
        if self._index is not None:
            self.seek(self._index + offset)

    def set_speed(self, speed: float) -> None:
        """
        Set playback speed while preserving progress through the current interval.

        :param speed: Supported ratio of simulation time to wall-clock time.
        :raises ValueError: The requested speed is unsupported.
        """
        if speed not in PLAYBACK_SPEEDS:
            raise ValueError("Choose a supported replay speed.")

        if speed == self._speed:
            return

        if self._direction != PlaybackDirection.PAUSED:
            now = self._clock()
            self._anchor_time = self._elapsed_position(now)
            self._anchor_clock = now

        self._speed = speed
        self.changed.emit()

    def _elapsed_position(self, now: float) -> float:
        """
        Map elapsed wall time to the playback clock in simulation seconds.

        :param now: Current monotonic wall-clock time in seconds.
        :return: Simulation time reached, which may lie between snapshots.
        """
        return self._anchor_time + (now - self._anchor_clock) * (
            self._speed * self._direction
        )

    def advance(self) -> None:
        """Publish the recorded snapshot reached by the playback clock."""
        if self._direction == PlaybackDirection.PAUSED:
            return

        # Base playback on elapsed time so slow paints cannot accumulate delay.
        # Hold each observation until the next recorded time in this direction.
        time = self._elapsed_position(self._clock())
        if self._direction == PlaybackDirection.FORWARD:
            index = bisect_right(self._times, time) - 1
            at_boundary = index == self.count - 1
        else:
            index = bisect_left(self._times, time)
            at_boundary = index == 0

        if at_boundary:
            self._halt()

        if index != self._index or at_boundary:
            self._index = index
            self.changed.emit()
