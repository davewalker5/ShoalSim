"""Verify navigation and elapsed-time playback using recorded snapshots."""

from collections.abc import Iterator
from dataclasses import replace

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from shoalsim.model.configuration import DEFAULTS
from shoalsim.model.state import Snapshot
from shoalsim.persistence.recording import RunRecording
from shoalsim.ui.analysis.replay import PlaybackDirection, ReplayController


@pytest.fixture
def replay() -> Iterator[ReplayController]:
    """
    Provide a replay controller with a Qt event dispatcher.

    :yield: Empty replay controller.
    """
    application = QApplication.instance() or QApplication([])
    controller = ReplayController()
    yield controller
    controller.pause()
    application.processEvents()


def _recording(*steps: int) -> RunRecording:
    """
    Build observations at exact half-second simulation steps.

    :param steps: Recorded simulation steps.
    :return: In-memory recording.
    """
    return RunRecording(
        replace(DEFAULTS, time_step=0.5),
        1,
        tuple(Snapshot(np.array([[1.0, 2.0]]), np.zeros(1), step) for step in steps),
        False,
        "original checksum",
    )


def test_empty_single_and_replacement(replay: ReplayController) -> None:
    """
    Handle absent and single observations and reset on recording replacement.

    :param replay: Initially empty replay controller.
    """
    replay.play()
    replay.stop()
    assert replay.index is None
    assert replay.time is None
    assert replay.sample is None
    assert replay.count == 0
    assert replay.duration == 0
    replay.load(_recording())
    assert replay.index is None

    recording = _recording(3)
    replay.load(recording)
    replay.play()
    replay.play(PlaybackDirection.REVERSE)
    assert replay.direction == PlaybackDirection.PAUSED
    assert replay.sample is recording.samples[0]
    assert replay.time == 1.5
    assert replay.duration == 0

    replay.load(_recording(0, 2, 5))
    replay.set_speed(4)
    replay.seek(1)
    replay.play()
    replacement = _recording(0, 1)
    replay.load(replacement)
    assert replay.recording is replacement
    assert replay.sample is replacement.samples[0]
    assert replay.direction == PlaybackDirection.PAUSED
    assert replay.speed == 1
    assert not replay._timer.isActive()


def test_seek_and_integrity(replay: ReplayController) -> None:
    """
    Select actual observations by index or time without modifying any evidence.

    :param replay: Initially empty replay controller.
    """
    recording = _recording(0, 2, 6, 9)
    snapshots = recording.samples
    original = [
        (sample.positions.copy(), sample.headings.copy()) for sample in snapshots
    ]
    replay.load(recording)
    replay.play()
    replay.seek_time(2)
    assert replay.direction == PlaybackDirection.PAUSED
    assert replay.index == 1
    replay.seek_time(2.1)
    assert replay.index == 2
    replay.step(-1)
    assert replay.time == 1
    replay.step(1)
    assert replay.time == 3
    replay.seek(99)
    assert replay.sample is snapshots[-1]
    replay.seek_time(-10)
    assert replay.sample is snapshots[0]
    replay.seek(2)
    replay.stop()
    assert replay.index == 0

    assert recording.samples is snapshots
    assert recording.source_checksum == "original checksum"
    assert recording.config.time_step == 0.5
    for sample, (positions, headings) in zip(snapshots, original, strict=True):
        np.testing.assert_array_equal(sample.positions, positions)
        np.testing.assert_array_equal(sample.headings, headings)


def test_elapsed_playback(replay: ReplayController) -> None:
    """
    Follow irregular recorded intervals and preserve speed changes and pauses.

    :param replay: Replay fixture providing a Qt event dispatcher.
    """
    now = 0.0
    timed = ReplayController(replay, clock=lambda: now)
    timed.load(_recording(0, 2, 6, 10))
    timed.play()
    now = 0.5
    timed.set_speed(2)
    now = 0.75
    timed.advance()
    assert timed.index == 1
    now = 1.5
    timed.advance()
    assert timed.index == 1
    timed.pause()
    now = 10
    timed.advance()
    assert timed.time == 1
    timed.play()
    now = 12.25
    timed.advance()
    assert timed.time == 5
    assert timed.direction == PlaybackDirection.PAUSED
    assert not timed._timer.isActive()

    timed.play(PlaybackDirection.REVERSE)
    now = 13.125
    timed.advance()
    assert timed.time == 5
    now = 13.25
    timed.advance()
    assert timed.time == 3
    now = 15
    timed.advance()
    assert timed.time == 0
    assert timed.direction == PlaybackDirection.PAUSED

    timed.play()
    timed.stop()
    assert timed.time == 0
    assert timed.direction == PlaybackDirection.PAUSED


def test_invalid_replay_inputs(replay: ReplayController) -> None:
    """
    Reject invalid time and speed requests without replacing a valid run.

    :param replay: Initially empty replay controller.
    """
    recording = _recording(0, 1)
    replay.load(recording)
    with pytest.raises(ValueError, match="increasing"):
        replay.load(_recording(0, 0))

    with pytest.raises(ValueError, match="finite"):
        replay.seek_time(float("nan"))

    with pytest.raises(ValueError, match="speed"):
        replay.set_speed(0)

    assert replay.recording is recording
    assert replay.index == 0
