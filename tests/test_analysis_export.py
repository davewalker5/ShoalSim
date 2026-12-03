"""Verify the exported workbook and recovery from an interrupted write."""

from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from threading import Event

import pytest
from openpyxl import load_workbook
from xlsxwriter.exceptions import FileCreateError

from shoalsim import analysis_export
from shoalsim.analysis import RunAnalysis, analyse
from shoalsim.configuration import DEFAULTS
from shoalsim.model import Simulation
from shoalsim.recording import Recorder


@pytest.fixture
def run_analysis(tmp_path: Path) -> RunAnalysis:
    """
    Analyse two snapshots from a deterministic single-fish recording.

    :param tmp_path: Directory for the source recording.
    :return: Completed analysis containing both zero and unavailable measurements.
    """
    simulation = Simulation(replace(DEFAULTS, population=1, seed=91, time_step=0.1))
    recorder = Recorder(simulation.config, 2, simulation.snapshot)
    for _ in range(2):
        recorder.capture(simulation.advance())

    source = tmp_path / "recording.json"
    source.write_bytes(b"".join(recorder.json_chunks()))
    return analyse(source, None, 1.25, Event(), lambda _: None)


def test_export_workbook_contents(run_analysis: RunAnalysis, tmp_path: Path) -> None:
    """
    Read back the four analytical tables using an independent XLSX reader.

    :param run_analysis: Completed recording analysis.
    :param tmp_path: Directory for the exported workbook.
    """
    destination = tmp_path / "analysis.xlsx"
    source_bytes = run_analysis.source.read_bytes()
    analysis_export.export_analysis(run_analysis, destination)

    workbook = load_workbook(destination, read_only=True)
    try:
        assert workbook.sheetnames == [
            "Samples",
            "Summary Statistics",
            "Simulation Settings",
            "Recording Metadata",
        ]
        headers, initial, later = workbook["Samples"].values
        assert headers == (
            "Simulation step",
            "Simulation time (s)",
            "Polarisation (unitless)",
            "Rotational order (unitless)",
            "Mean nearest-neighbour distance (BL)",
            "Radius of gyration (BL)",
            "Mean speed (BL/s)",
            "Close encounters (pairs)",
        )
        assert initial[:2] == (0, 0)
        assert later[:2] == (2, pytest.approx(0.2))

        # A lone fish has no nearest neighbour and forms no encounter pairs.
        assert initial[4] is None
        assert type(initial[7]) is int
        assert initial[7] == 0

        headers, *rows = workbook["Summary Statistics"].values
        assert headers == (
            "Metric",
            "Valid",
            "Unavailable",
            "Minimum",
            "Maximum",
            "Mean",
            "Median",
            "SD",
        )
        statistics = {row[0]: row[1:] for row in rows}
        assert statistics["Mean nearest-neighbour distance (BL)"] == (
            0,
            2,
            None,
            None,
            None,
            None,
            None,
        )
        assert statistics["Close encounters (pairs)"] == (2, 0, 0, 0, 0, 0, 0)

        headers, *rows = workbook["Simulation Settings"].values
        assert headers == ("Setting", "Value")
        settings = dict(rows)
        assert settings["Fish"] == 1
        assert settings["Seed"] == 91

        headers, *rows = workbook["Recording Metadata"].values
        assert headers == ("Field", "Value")
        metadata = dict(rows)
        assert metadata["Filename"] == run_analysis.source.name
        assert metadata["Checksum (SHA-256)"] == sha256(source_bytes).hexdigest()
        assert metadata["Recorded steps"] == "0–2"
        assert metadata["Encounter threshold (BL)"] == "1.25"
    finally:
        workbook.close()

    assert run_analysis.source.read_bytes() == source_bytes


def test_failed_export_preserves_files_and_can_be_retried(
    run_analysis: RunAnalysis, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Preserve both files during a partial write and retry the same analysis.

    :param run_analysis: Completed recording analysis.
    :param tmp_path: Directory for the exported workbook.
    :param monkeypatch: Fixture for simulating a workbook write failure.
    """
    destination = tmp_path / "analysis.xlsx"
    analysis_export.export_analysis(run_analysis, destination)
    existing_workbook = destination.read_bytes()
    source_bytes = run_analysis.source.read_bytes()

    def fail_write(analysis: RunAnalysis, path: Path) -> None:
        """
        Simulate a workbook write that fails after producing partial output.

        :param analysis: Completed recording analysis.
        :param path: Temporary workbook path.
        :raises FileCreateError: Simulated write failure.
        """
        assert analysis is run_analysis
        path.write_bytes(b"partial workbook")
        raise FileCreateError("simulated write failure")

    with monkeypatch.context() as patch:
        patch.setattr(analysis_export, "_write_workbook", fail_write)
        with pytest.raises(OSError, match="simulated write failure"):
            analysis_export.export_analysis(run_analysis, destination)

    assert destination.read_bytes() == existing_workbook
    assert run_analysis.source.read_bytes() == source_bytes
    assert set(tmp_path.iterdir()) == {destination, run_analysis.source}

    analysis_export.export_analysis(run_analysis, destination)
    workbook = load_workbook(destination, read_only=True)
    try:
        assert workbook["Samples"]["A3"].value == 2
    finally:
        workbook.close()

    assert run_analysis.source.read_bytes() == source_bytes
