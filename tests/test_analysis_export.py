"""Verify the exported workbook and recovery from an interrupted write."""

from dataclasses import replace
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from threading import Event

import numpy as np
import pytest
from openpyxl import load_workbook
from xlsxwriter.exceptions import FileCreateError

from shoalsim.analysis.group_measurement import measure_groups
from shoalsim.analysis.run_analysis import METRICS, RunAnalysis, analyse
from shoalsim.model.configuration import DEFAULTS
from shoalsim.model.simulation import Simulation
from shoalsim.model.spatial import SpatialGroupSettings, identify_groups
from shoalsim.model.state import Snapshot
from shoalsim.persistence import analysis_export
from shoalsim.persistence.analysis_export import ExportDataset
from shoalsim.persistence.recording import Recorder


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
            "Summary",
            "Settings",
            "Metadata",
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
            "Sample index",
        )
        assert initial[:2] == (0, 0)
        assert later[:2] == (2, pytest.approx(0.2))
        assert (initial[-1], later[-1]) == (1, 2)

        # A lone fish has no nearest neighbour and forms no encounter pairs.
        assert initial[4] is None
        assert type(initial[7]) is int
        assert initial[7] == 0

        headers, *rows = workbook["Summary"].values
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

        headers, *rows = workbook["Settings"].values
        assert headers == ("Setting", "Value")
        settings = dict(rows)
        assert settings["Fish"] == 1
        assert settings["Seed"] == 91

        headers, *rows = workbook["Metadata"].values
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

    def fail_write(
        analysis: RunAnalysis,
        path: Path,
        datasets: analysis_export.ExportDataset,
        group_settings: analysis_export.SpatialGroupSettings,
    ) -> None:
        """
        Simulate a workbook write that fails after producing partial output.

        :param analysis: Completed recording analysis.
        :param path: Temporary workbook path.
        :param datasets: Selected analytical datasets.
        :param group_settings: Group connectivity settings.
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


@pytest.fixture
def grouped_analysis(tmp_path: Path) -> RunAnalysis:
    """
    Analyse a run spanning full grouping, isolation and periodic groups.

    :param tmp_path: Directory for the source recording.
    :return: Deterministic analysis with changing group sizes and membership.
    """
    config = replace(DEFAULTS, population=6, width=100, time_step=0.1)
    positions = (
        (99.5, 0.5, 20, 20, 20, 50),
        (20, 30, 40, 50, 60, 70),
        (20, 20, 21, 21, 22, 22),
        (20, 21, 40, 41, 60, 61),
    )
    samples = [
        Snapshot(
            np.column_stack((x, np.ones(6))),
            np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]),
            step,
        )
        for step, x in enumerate(positions)
    ]
    recorder = Recorder(config, 1, samples[0])
    for sample in samples[1:]:
        recorder.capture(sample)

    source = tmp_path / "groups.json"
    source.write_bytes(b"".join(recorder.json_chunks()))
    return analyse(source, None, 1.5, Event(), lambda _: None)


def test_dataset_selections(run_analysis: RunAnalysis, tmp_path: Path) -> None:
    """
    Verify every non-empty selection and reject an export with no datasets.

    :param run_analysis: Source analysis for all selection combinations.
    :param tmp_path: Directory for the exported workbooks.
    """
    destination = tmp_path / "selected.xlsx"
    expected_sheets = {
        ExportDataset.WHOLE_POPULATION: ["Samples", "Summary"],
        ExportDataset.GROUPS: ["Groups"],
        ExportDataset.GROUP_RELATIONSHIPS: ["Group Relationships"],
        ExportDataset.GROUP_AGGREGATES: ["Spatial Structure", "Population"],
        ExportDataset.EVENT_TIMELINE: ["Event Timeline"],
    }
    with pytest.raises(ValueError, match="at least one"):
        analysis_export.export_analysis(run_analysis, destination, ExportDataset(0))

    assert not destination.exists()
    for count in range(1, len(expected_sheets) + 1):
        for selection in combinations(expected_sheets, count):
            datasets = ExportDataset(0)
            sheets = []
            for dataset in selection:
                datasets |= dataset
                sheets.extend(expected_sheets[dataset])

            analysis_export.export_analysis(run_analysis, destination, datasets)
            workbook = load_workbook(destination, read_only=True)
            try:
                assert workbook.sheetnames == [*sheets, "Settings", "Metadata"]
                if ExportDataset.GROUPS in selection:
                    assert len(list(workbook["Groups"].values)) == 1
            finally:
                workbook.close()


def test_group_export_matches_replay_measurements(
    grouped_analysis: RunAnalysis, tmp_path: Path
) -> None:
    """
    Relate exported group rows to replay measurements across the complete run.

    :param grouped_analysis: Analysis with changing connectivity across samples.
    :param tmp_path: Directory for the exported workbook.
    """
    destination = tmp_path / "groups.xlsx"
    settings = SpatialGroupSettings(1.0)
    analysis_export.export_analysis(
        grouped_analysis,
        destination,
        ExportDataset.WHOLE_POPULATION
        | ExportDataset.GROUPS
        | ExportDataset.GROUP_AGGREGATES
        | ExportDataset.GROUP_RELATIONSHIPS,
        settings,
    )
    workbook = load_workbook(destination, read_only=True)
    try:
        headings, *groups = workbook["Groups"].values
        assert headings[3] == "Persistent Group ID"
        geometry = headings.index("Centre X (BL)")
        assert headings[geometry : geometry + 4] == (
            "Centre X (BL)",
            "Centre Y (BL)",
            "X extent (BL)",
            "Y extent (BL)",
        )
        assert groups[0][geometry : geometry + 4] == pytest.approx((0, 1, 1, 0))
        assert groups[1][geometry : geometry + 4] == pytest.approx((20, 1, 0, 0))
        pair_headings, *pairs = workbook["Group Relationships"].values
        assert pair_headings[3:5] == ("Source Group ID", "Target Group ID")
        assert pairs[0][3:5] == ("G1", "G2")
        assert pairs[0][5] == pytest.approx(20)
        assert pairs[0][6] == pytest.approx(19.5)
        assert pairs[0][-1] is None
        assert [row[3] for row in groups] == ["G1", "G2", "G3", "G3", "G4", "G5"]
        _, *population = workbook["Samples"].values
        _, *structure = workbook["Spatial Structure"].values
        _, *aggregates = workbook["Population"].values
        assert len(population) == len(structure) == len(aggregates) == 4
        assert [row[4:7] for row in structure] == [
            (2, 1, 5),
            (0, 6, 0),
            (1, 0, 6),
            (3, 0, 6),
        ]
        assert structure[0][7] == pytest.approx(5 / 6)
        assert structure[1][7:] == (0, None, 0)
        assert aggregates[1][3:] == (None,) * 10 + (0,)
        assert groups[1][6] is None  # Coincident fish have no defined rotation.
        assert workbook["Spatial Structure"]["H2"].number_format == "0.0%"

        config = grouped_analysis.recording.config
        for index, sample in enumerate(grouped_analysis.recording.samples, start=1):
            step, time, *_, sample_index = population[index - 1]
            keys = (sample_index, step, time)
            assert keys == (index, sample.step, pytest.approx(sample.step * 0.1))
            assert structure[index - 1][:3] == aggregates[index - 1][:3] == keys
            connectivity = identify_groups(sample, config, settings)
            measured = measure_groups(sample, config, connectivity, 1.5)
            sample_groups = [row for row in groups if row[:3] == keys]
            assert len(sample_groups) == measured.group_count
            assert sum(row[4] for row in sample_groups) == measured.grouped_count
            for row, group in zip(sample_groups, measured.groups, strict=True):
                assert row[4] == group.size
                for value, metric in zip(
                    row[5 : 5 + len(METRICS)], METRICS, strict=True
                ):
                    expected = getattr(group.behaviour, metric.field)
                    if expected is None:
                        assert value is None
                    else:
                        assert value == pytest.approx(expected, rel=1e-14)

            aggregate = aggregates[index - 1]
            for column, metric in enumerate(METRICS[:-1]):
                means = getattr(measured.aggregate, metric.field)
                assert aggregate[3 + column * 2] == pytest.approx(means.group_weighted)
                assert aggregate[4 + column * 2] == pytest.approx(
                    means.individual_weighted
                )

            assert aggregate[-1] == sum(row[4 + len(METRICS)] for row in sample_groups)

        metadata = dict(workbook["Metadata"].values)
        assert metadata["Group distance (BL)"] == 1
        assert metadata["Group identity scope"] == "Recording and group distance"
        assert metadata["Export schema version"] == 8
        assert "Individual group measurements" in metadata["Exported datasets"]
    finally:
        workbook.close()


def test_group_row_limit_preserves_destination(
    grouped_analysis: RunAnalysis, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Reject a group sheet that would exceed capacity during streaming.

    :param grouped_analysis: Analysis with multiple groups in one sample.
    :param tmp_path: Directory for the existing workbook.
    :param monkeypatch: Fixture for simulating the XLSX row limit.
    """
    destination = tmp_path / "groups.xlsx"
    datasets = ExportDataset.GROUPS
    settings = SpatialGroupSettings(1.0)
    analysis_export.export_analysis(grouped_analysis, destination, datasets, settings)
    original = destination.read_bytes()
    monkeypatch.setattr(analysis_export, "_MAX_SAMPLE_ROWS", 4)
    with pytest.raises(ValueError, match="Groups dataset exceeds"):
        analysis_export.export_analysis(
            grouped_analysis, destination, datasets, settings
        )

    assert destination.read_bytes() == original
    assert set(tmp_path.iterdir()) == {destination, grouped_analysis.source}


def test_event_timeline_matches_analysis_at_applied_group_distance(
    grouped_analysis: RunAnalysis, tmp_path: Path
) -> None:
    """Export identical timeline records from cached events or the source samples.

    :param grouped_analysis: Recording analysed without connectivity settings.
    :param tmp_path: Location for the timeline workbook.
    """
    settings = SpatialGroupSettings(1.0)
    analysed = analyse(
        grouped_analysis.source,
        grouped_analysis.recording,
        grouped_analysis.encounter_distance,
        Event(),
        lambda _: None,
        group_settings=settings,
    )
    assert analysed.structural_events
    exports = []
    destination = tmp_path / "timeline.xlsx"
    for analysis in (analysed, grouped_analysis):
        analysis_export.export_analysis(
            analysis, destination, ExportDataset.EVENT_TIMELINE, settings
        )
        workbook = load_workbook(destination, read_only=True)
        try:
            headings, *rows = workbook["Event Timeline"].values
            assert headings == (
                "Time (s)",
                "Step",
                "Event Type",
                "Event description",
            )
            assert [row[0] for row in rows] == pytest.approx(
                [event.timestamp for event in analysed.structural_events]
            )
            assert [row[1] for row in rows] == [
                event.step for event in analysed.structural_events
            ]
            assert rows[0][2] == "Group formation"
            assert rows[0][3].startswith("Initial sample")
            assert "Unverified" in rows[-1][3]
            exports.append(rows)
        finally:
            workbook.close()

    assert exports[0] == exports[1]
