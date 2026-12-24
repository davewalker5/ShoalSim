"""Run fixed-step simulations from the command line."""

import argparse
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path

from shoalsim.model.simulation import Simulation
from shoalsim.persistence.preset import Preset
from shoalsim.persistence.recording import Recorder


def parse_duration(value: str) -> Decimal:
    """
    Parse a positive simulation duration in seconds.

    :param value: Command-line argument.
    :return: Exact decimal duration.
    :raises argparse.ArgumentTypeError: The duration is invalid.
    """
    try:
        duration = Decimal(value)
    except InvalidOperation as error:
        raise argparse.ArgumentTypeError(
            "duration must be a positive number"
        ) from error

    if not duration.is_finite() or duration <= 0:
        raise argparse.ArgumentTypeError("duration must be finite and positive")

    return duration


def simulate(preset_path: Path, duration: Decimal, destination: Path) -> None:
    """
    Advance the fixed-step simulation and publish its standard JSON recording.

    :param preset_path: Simulation preset with model settings and recording interval.
    :param duration: Requested simulated seconds.
    :param destination: Run recording to write.
    :raises ValueError: The duration is too short or recording capacity is exceeded.
    :raises OSError: The recording could not be written.
    """
    preset = Preset.load(preset_path)
    time_step = Fraction(str(preset.config.time_step))
    steps = Fraction(duration) // time_step
    if steps < 1:
        raise ValueError("Duration must cover at least one simulation step.")

    simulation = Simulation(preset.config)
    recorder = Recorder(preset.config, preset.recording.interval, simulation.snapshot)
    for _ in range(steps):
        recorder.capture(simulation.advance())
        if recorder.interrupted:
            raise ValueError(
                "Recording capacity exceeded. Use a larger recording interval."
            )

    recorder.save(destination)

    print(f"Saved {recorder.sample_count:,} samples to {destination}.")
