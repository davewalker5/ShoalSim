"""Verify individual escape acceleration, termination and recorded measurement."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from shoalsim.analysis.group_measurement import measure_groups
from shoalsim.analysis.measurement import measure
from shoalsim.model.configuration import DEFAULTS, Boundary, Configuration
from shoalsim.model.simulation import Simulation
from shoalsim.model.spatial import SpatialGroupSettings, identify_groups
from shoalsim.persistence.recording import Recorder, RunRecording

ENCOUNTER = replace(
    DEFAULTS,
    population=2,
    width=20,
    height=20,
    noise=0,
    repulsion_radius=0,
    orientation_radius=0,
    attraction_radius=0,
    predator_enabled=True,
    predator_chase_speed=0,
    predator_avoidance_weight=0,
    predator_detection_radius=2,
    escape_speed_multiplier=1.75,
    time_step=0.25,
)


def test_acceleration_cap_and_immediate_return() -> None:
    """Boost only fish within detection range and reset speed on leaving it."""
    positions = np.array([[11.0, 10.0], [12.0, 10.0]])
    simulation = Simulation(ENCOUNTER, positions=positions, headings=np.zeros(2))
    initial = simulation.snapshot
    np.testing.assert_array_equal(initial.speeds, [2, 2])
    for expected in ([3, 2], [3.5, 2], [2, 2]):
        sample = simulation.advance()
        assert sample.speeds is not None
        assert not sample.speeds.flags.writeable
        np.testing.assert_allclose(sample.speeds, expected)
        np.testing.assert_allclose(
            sample.positions[:, 0] - positions[:, 0],
            np.array(expected) * ENCOUNTER.time_step,
        )
        positions = sample.positions

    np.testing.assert_array_equal(initial.speeds, [2, 2])


@pytest.mark.parametrize("boundary", list(Boundary))
def test_escape_speed_near_arena_edge(boundary: Boundary) -> None:
    """Use shortest-image detection and apply the configured boundary to movement.

    :param boundary: Periodic or enclosed arena setting.
    """
    config = replace(
        ENCOUNTER,
        boundary=boundary,
        predator_x_percent=95,
        population=1,
    )
    simulation = Simulation(
        config, positions=np.array([[0.1, 10.0]]), headings=np.array([np.pi])
    )
    sample = simulation.advance()
    expected_x = 19.35 if boundary is Boundary.PERIODIC else 0.4
    assert sample.positions[0, 0] == pytest.approx(expected_x)
    expected_speed = 3 if boundary is Boundary.PERIODIC else 2
    np.testing.assert_array_equal(sample.speeds, [expected_speed])
    if boundary is Boundary.ENCLOSED:
        assert sample.headings[0] == pytest.approx(0)


def test_speed_boost_disabled_at_multiplier_one() -> None:
    """Keep normal movement even during direct predator detection."""
    config = replace(ENCOUNTER, escape_speed_multiplier=1)
    simulation = Simulation(
        config, positions=np.array([[11.0, 10.0], [15.0, 10.0]]), headings=np.zeros(2)
    )
    sample = simulation.advance()
    assert sample.speeds is None
    np.testing.assert_allclose(sample.positions[:, 0], [11.5, 15.5])


def test_recorded_speeds_feed_population_and_group_metrics(tmp_path: Path) -> None:
    """Use sampled speeds in measurements and reject malformed recordings.

    :param tmp_path: Temporary directory for the test recording.
    """
    simulation = Simulation(
        ENCOUNTER,
        positions=np.array([[11.0, 10.0], [12.0, 10.0]]),
        headings=np.zeros(2),
    )
    recorder = Recorder(ENCOUNTER, 1, simulation.snapshot)
    recorder.capture(simulation.advance())
    path = tmp_path / "escape.json"
    recorder.save(path)
    sample = RunRecording.load(path).samples[-1]
    assert sample.speeds is not None and not sample.speeds.flags.writeable
    assert measure(sample, ENCOUNTER).mean_speed == pytest.approx(2.5)
    groups = identify_groups(sample, ENCOUNTER, SpatialGroupSettings(5))
    assert measure_groups(sample, ENCOUNTER, groups).groups[0].behaviour.mean_speed == (
        pytest.approx(2.5)
    )

    data = json.loads(path.read_text(encoding="utf-8"))
    data["samples"][-1]["speeds"] = [4, 2]
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid fish speeds"):
        RunRecording.load(path)


def test_stage_one_recording_loads_with_escape_speed_disabled(tmp_path: Path) -> None:
    """Load recordings and presets saved before escape settings were introduced.

    :param tmp_path: Temporary directory for the Stage 1 recording.
    """
    config = replace(ENCOUNTER, escape_speed_multiplier=1)
    simulation = Simulation(config)
    recorder = Recorder(config, 1, simulation.snapshot)
    data = json.loads(b"".join(recorder.json_chunks()))
    data["schema_version"] = 2
    del data["snapshot_units"]["speed"]
    parameters = data["configuration"]["parameters"]
    for name in tuple(parameters):
        if name.startswith(("escape_", "social_")):
            del parameters[name]

    assert Configuration.from_json(json.dumps(data["configuration"])) == config

    path = tmp_path / "stage-one.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    run = RunRecording.load(path)
    assert run.config == config
    assert measure(run.samples[0], config).mean_speed == config.speed


def test_recovery_decays_the_actual_boost_and_returns_to_normal_speed() -> None:
    """Decay a partially accelerated fish over a non-integral number of steps."""
    config = replace(
        ENCOUNTER,
        population=1,
        predator_detection_radius=1.5,
        escape_recovery_timescale=0.6,
    )
    simulation = Simulation(
        config, positions=np.array([[11.0, 10.0]]), headings=np.zeros(1)
    )
    for expected in (3, 2 + 0.35 / 0.6, 2 + 0.1 / 0.6, 2, 2):
        sample = simulation.advance()
        np.testing.assert_allclose(sample.speeds, [expected])


def test_renewed_detection_interrupts_recovery() -> None:
    """Resume capped acceleration when a wrapping fish re-enters detection range."""
    config = replace(
        ENCOUNTER,
        population=1,
        width=8,
        predator_detection_radius=1.5,
        escape_recovery_timescale=4,
    )
    simulation = Simulation(
        config, positions=np.array([[5.0, 10.0]]), headings=np.zeros(1)
    )
    for _ in range(16):
        before = simulation.snapshot
        assert before.speeds is not None
        after = simulation.advance()
        if before.step and abs(before.positions[0, 0] - 4) < 1.5:
            assert 2 < before.speeds[0] < 3
            np.testing.assert_allclose(
                after.speeds, [min(before.speeds[0] + 1, config.escape_speed)]
            )
            break
    else:
        pytest.fail("Fish did not return to the predator during recovery.")


@pytest.mark.parametrize("duration", [-0.001, 60.001, float("nan")])
def test_invalid_recovery_duration(duration: float) -> None:
    """Reject recovery times outside the settings range.

    :param duration: Invalid recovery time in seconds.
    """
    with pytest.raises(ValueError, match="Escape recovery time"):
        replace(DEFAULTS, escape_recovery_timescale=duration)


def test_stage_four_configuration_defaults_to_immediate_recovery() -> None:
    """Use zero recovery time when loading data recorded before Stage 5."""
    config = replace(ENCOUNTER, escape_recovery_timescale=0.5)
    assert Configuration.from_json(config.to_json()) == config
    data = json.loads(config.to_json())
    del data["parameters"]["escape_recovery_timescale"]
    assert Configuration.from_json(json.dumps(data)) == replace(
        config, escape_recovery_timescale=0
    )
