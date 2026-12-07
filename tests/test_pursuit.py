"""Check local target selection, synchronous avoidance and pursuit recording."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from shoalsim.model.configuration import (
    DEFAULTS,
    Boundary,
    Headings,
    PredatorMode,
)
from shoalsim.model.simulation import Simulation
from shoalsim.persistence.recording import Recorder, RunRecording

CHASE = replace(
    DEFAULTS,
    width=40,
    height=40,
    population=5,
    speed=0,
    noise=0,
    predator_enabled=True,
    predator_mode=PredatorMode.NEAREST,
    predator_chase_turn_rate=3600,
    predator_chase_group_distance=2,
    predator_chase_radius=12,
)


@pytest.mark.parametrize(
    ("mode", "expected_x"), [(PredatorMode.NEAREST, 20.2), (PredatorMode.LARGEST, 19.8)]
)
def test_chase_selects_local_target(mode: PredatorMode, expected_x: float) -> None:
    """Choose between a near singleton and a farther group of detected fish.

    :param mode: Target selection policy.
    :param expected_x: Predator X coordinate after the first step.
    """
    config = replace(CHASE, predator_mode=mode, boundary=Boundary.ENCLOSED)
    positions = np.array([[21, 20], [15, 20], [14, 20], [6, 20], [5, 20]])
    sample = Simulation(config, positions=positions).advance()
    assert sample.predator is not None
    assert sample.predator.position == pytest.approx((expected_x, 20.0))


def test_pursuit_uses_nearest_image_and_turn_limit() -> None:
    """Turn toward a fish across the seam by at most the configured angle."""
    config = replace(
        CHASE, population=1, predator_x_percent=2.5, predator_chase_turn_rate=90
    )
    simulation = Simulation(config, positions=np.array([[39.0, 21.0]]))
    sample = simulation.advance()
    assert sample.predator is not None
    assert sample.predator.heading == pytest.approx(np.deg2rad(4.5))


def test_unseen_fish_does_not_steer_predator() -> None:
    """Continue on the current heading if there are no detectable targets."""
    config = replace(CHASE, population=1, predator_chase_radius=2)
    sample = Simulation(config, positions=np.array([[20.0, 25.0]])).advance()
    assert sample.predator is not None
    assert sample.predator.position == pytest.approx((20.2, 20.0))


def test_chase_recording_and_seeded_initial_heading(tmp_path: Path) -> None:
    """Replay recorded predator poses and reject a missing pursuit sample.

    :param tmp_path: Temporary folder for the recording.
    """
    config = replace(CHASE, predator_chase_headings=Headings.RANDOM)
    first, second = Simulation(config), Simulation(config)
    baseline = Simulation(replace(config, predator_enabled=False))
    np.testing.assert_array_equal(first.snapshot.positions, baseline.snapshot.positions)
    np.testing.assert_array_equal(first.snapshot.headings, baseline.snapshot.headings)
    assert first.snapshot.predator == second.snapshot.predator
    recorder = Recorder(config, 2, first.snapshot)
    poses = [first.snapshot.predator]
    for step in range(1, 11):
        sample = first.advance()
        assert sample.predator == second.advance().predator
        recorder.capture(sample)
        if step % 2 == 0:
            poses.append(sample.predator)

    path = tmp_path / "chase.json"
    path.write_bytes(b"".join(recorder.json_chunks()))
    recording = RunRecording.load(path)
    assert recording.config == config
    assert [sample.predator for sample in recording.samples] == poses
    data = json.loads(path.read_text(encoding="utf-8"))
    del data["samples"][1]["predator"]
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid pursuit predator state"):
        RunRecording.load(path)


def test_fish_responds_to_current_chase_position() -> None:
    """Use the current predator position to steer away during pursuit."""
    config = replace(
        CHASE,
        population=1,
        predator_chase_speed=100,
        predator_chase_radius=1,
        predator_detection_radius=2,
        turn_rate=3600,
    )
    simulation = Simulation(
        config, positions=np.array([[25.0, 21.0]]), headings=np.array([0.0])
    )
    first = simulation.advance()
    second = simulation.advance()
    assert first.predator is not None
    assert first.predator.position == pytest.approx((25, 20))
    assert first.headings[0] == pytest.approx(0)
    assert second.headings[0] == pytest.approx(np.pi / 2)
