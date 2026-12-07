"""Bounded wall-clock scheduling for fixed simulation steps."""

from math import isfinite
from time import perf_counter

from PySide6.QtCore import QObject, Qt, QTimer, Signal

from shoalsim.analysis.measurement import (
    DEFAULT_ENCOUNTER_DISTANCE,
    DEFAULT_MEASUREMENT_INTERVAL,
    Measurements,
    measure,
)
from shoalsim.model.configuration import Configuration
from shoalsim.model.simulation import Simulation
from shoalsim.model.state import Snapshot
from shoalsim.persistence.recording import Recorder

SCHEDULER_INTERVAL_MS = 16
MAX_STEPS_PER_TICK = 8
TICK_BUDGET_SECONDS = 0.012


class Controller(QObject):
    """
    Advance the model in fixed simulation steps on the Qt GUI thread.

    A timer converts elapsed wall-clock time into simulation time at the
    selected playback rate. Each callback advances the model directly, with
    no worker or queue of pending steps. Live measurements and recording
    capture happen at their respective step intervals during advancement.
    The controller signals the GUI once after a batch that advanced the model.

    Each callback can advance at most eight steps and checks a 12 ms
    wall-clock budget after each step. A step already underway can finish
    after that budget. Excess elapsed time is discarded so the GUI can
    handle input and redraws between batches. Playback can therefore fall
    behind the selected rate when the model is expensive to advance, while
    each completed step still advances the same amount of simulation time.
    """

    updated = Signal()

    def __init__(self, config: Configuration, parent: QObject) -> None:
        """
        Start with a paused model and an inactive timer.

        :param config: Initial model settings.
        :param parent: Qt object owning the controller.
        """
        super().__init__(parent)
        self.simulation = Simulation(config)
        self.measurement_interval = DEFAULT_MEASUREMENT_INTERVAL
        self._encounter_distance = DEFAULT_ENCOUNTER_DISTANCE
        self._measurement_snapshot: Snapshot | None = None
        self.measurements: Measurements | None = None
        self.recording: Recorder | None = None
        self.recording_interval: int | None = None
        self._playback = 1.0
        self._last_tick = 0.0
        self._credit = 0.0
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.setInterval(SCHEDULER_INTERVAL_MS)
        self._timer.timeout.connect(self._tick)

    @property
    def running(self) -> bool:
        """Return whether the simulation is playing."""
        return self._timer.isActive()

    def start(self) -> None:
        """Start accumulating elapsed time for simulation steps."""
        if not self.running:
            self._last_tick = perf_counter()
            self._timer.start()
            self.updated.emit()

    def pause(self) -> None:
        """Stop automatic stepping and discard fractional playback time."""
        self._timer.stop()
        self._credit = 0.0
        self.updated.emit()

    def step(self) -> None:
        """Advance exactly one step if paused."""
        if not self.running:
            self._advance()
            self.updated.emit()

    def reset(self, config: Configuration) -> None:
        """
        Replace the current simulation with a paused seeded initial state.

        :param config: Settings to apply.
        """
        self._timer.stop()
        self._credit = 0.0
        self.simulation = Simulation(config)
        self._measurement_snapshot = None
        self.measurements = None
        self.recording = None
        self._begin_recording()
        self.updated.emit()

    def clear_measurements(self) -> None:
        """Clear the current reading until the next scheduled sample."""
        if self.measurements is not None:
            self._measurement_snapshot = None
            self.measurements = None
            self.updated.emit()

    def set_measurement_options(self, interval: int, encounter_distance: float) -> None:
        """
        Set the step cadence and apply the threshold to the displayed sample.

        :param interval: Positive number of steps between scheduled samples.
        :param encounter_distance: Strict close encounter threshold in BL.
        :raises ValueError: The interval or threshold is invalid.
        """
        if type(interval) is not int or interval < 1:
            raise ValueError("Measurement interval must be a positive integer.")

        if not isfinite(encounter_distance) or encounter_distance < 0:
            raise ValueError("Encounter distance must be finite and non-negative.")

        if encounter_distance != self._encounter_distance:
            if self._measurement_snapshot is not None:
                self.measurements = measure(
                    self._measurement_snapshot,
                    self.simulation.config,
                    encounter_distance,
                )

            self._encounter_distance = encounter_distance

        self.measurement_interval = interval
        self.updated.emit()

    def _sample_measurements(self) -> None:
        """Replace the live measurements with a sample of the current state."""
        self._measurement_snapshot = self.simulation.snapshot
        self.measurements = measure(
            self._measurement_snapshot, self.simulation.config, self._encounter_distance
        )

    def set_recording_interval(self, interval: int | None) -> None:
        """
        Select the interval for the next run or the current run at step zero.

        :param interval: Steps between samples, or None to disable recording.
        """
        if interval == self.recording_interval:
            return

        self.recording_interval = interval
        if self.simulation.snapshot.step == 0:
            self.recording = None
            self._begin_recording()

        self.updated.emit()

    def _begin_recording(self) -> None:
        """Capture step zero once when recording is enabled."""
        if (
            self.recording_interval is not None
            and self.recording is None
            and self.simulation.snapshot.step == 0
        ):
            self.recording = Recorder(
                self.simulation.config,
                self.recording_interval,
                self.simulation.snapshot,
            )

    def _advance(self) -> None:
        """Advance the simulation and capture any sample due at the new step."""
        snapshot = self.simulation.advance()
        if snapshot.step % self.measurement_interval == 0:
            self._sample_measurements()

        if self.recording is not None:
            self.recording.capture(snapshot)

    def set_playback(self, multiplier: float) -> None:
        """
        Change wall-clock pacing without altering the fixed simulation step.

        :param multiplier: Positive simulated seconds per wall-clock second.
        :raises ValueError: The multiplier is outside the supported range.
        """
        if not 0.25 <= multiplier <= 4:
            raise ValueError("Playback must be between 0.25× and 4×.")

        self._last_tick = perf_counter()
        self._credit = 0.0
        self._playback = multiplier

    def _tick(self) -> None:
        """Process due steps within a bounded budget and publish at most once."""
        now = perf_counter()
        time_step = self.simulation.config.time_step

        # Give playback credit in simulated seconds. Cap it so a delayed
        # callback cannot build up a backlog of steps to catch up on.
        self._credit = min(
            self._credit + (now - self._last_tick) * self._playback,
            time_step * MAX_STEPS_PER_TICK,
        )
        self._last_tick = now
        advanced = False
        while self._credit >= time_step:
            self._advance()
            self._credit -= time_step
            advanced = True

            # When the callback has used its time budget, keep only the
            # fraction of a step towards the next tick and give the GUI time
            # to process input and redraw.
            if perf_counter() - now >= TICK_BUDGET_SECONDS:
                self._credit %= time_step
                break

        # Refresh the GUI from the latest state once per batch. Measurements
        # and recording still follow their own simulation-step intervals.
        if advanced:
            self.updated.emit()
