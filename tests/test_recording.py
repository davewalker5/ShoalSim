"""Verify snapshot capture and the offline recording reader."""

import json
from pathlib import Path

import numpy as np
import pytest

from shoalsim import recording
from shoalsim.configuration import DEFAULTS
from shoalsim.model import Simulation
from shoalsim.recording import Recorder, RunRecording


def test_recording_round_trip(tmp_path: Path) -> None:
    """
    Recover the exact sampled trajectory and the applied settings.

    :param tmp_path: Directory for the exported recording.
    """
    simulation = Simulation(DEFAULTS)
    baseline = Simulation(DEFAULTS)
    recorder = Recorder(simulation.config, 2, simulation.snapshot)
    expected = [baseline.snapshot]
    for step in range(1, 8):
        recorder.capture(simulation.advance())
        snapshot = baseline.advance()
        if step % 2 == 0:
            expected.append(snapshot)

    path = tmp_path / "recording.json"
    path.write_bytes(b"".join(recorder.json_chunks()))
    run = RunRecording.load(path)
    assert run.config == DEFAULTS
    assert run.interval == 2
    assert not run.interrupted
    for restored, original in zip(run.samples, expected, strict=True):
        assert restored.step == original.step
        assert not restored.positions.flags.writeable
        assert not restored.headings.flags.writeable
        np.testing.assert_array_equal(restored.positions, original.positions)
        np.testing.assert_array_equal(restored.headings, original.headings)
        polarisation = abs(np.exp(1j * restored.headings).mean())
        assert polarisation == pytest.approx(abs(np.exp(1j * original.headings).mean()))


def test_recording_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Preserve captured samples and report an interruption when capacity is reached.

    :param tmp_path: Directory for the exported recording.
    :param monkeypatch: Fixture to reduce capacity for the test.
    """
    monkeypatch.setattr(recording, "MAX_SNAPSHOTS", 2)
    simulation = Simulation(DEFAULTS)
    recorder = Recorder(simulation.config, 1, simulation.snapshot)
    for _ in range(3):
        recorder.capture(simulation.advance())
    path = tmp_path / "recording.json"
    path.write_bytes(b"".join(recorder.json_chunks()))
    run = RunRecording.load(path)
    assert run.interrupted
    assert [sample.step for sample in run.samples] == [0, 1]


def test_recording_reader_rejects_invalid_inputs(tmp_path: Path) -> None:
    """
    Reject settings presets and malformed or unsupported recordings.

    :param tmp_path: Directory for test JSON files.
    """
    path = tmp_path / "recording.json"
    path.write_text(DEFAULTS.to_json(), encoding="utf-8")
    with pytest.raises(ValueError, match="run recording is required"):
        RunRecording.load(path)

    simulation = Simulation(DEFAULTS)
    recorder = Recorder(simulation.config, 1, simulation.snapshot)
    recorder.capture(simulation.advance())
    valid = b"".join(recorder.json_chunks())
    for field, replacement, error in (
        ("schema_version", True, "schema version"),
        ("model_version", 999, "model version"),
        ("samples", [], "coverage and samples"),
    ):
        data = json.loads(valid)
        data[field] = replacement
        path.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(ValueError, match=error):
            RunRecording.load(path)

    data = json.loads(valid)
    data["samples"].reverse()
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="step 0"):
        RunRecording.load(path)

    data = json.loads(valid)
    data["samples"][0]["fish"].pop()
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid fish states"):
        RunRecording.load(path)
