"""Verify experiment discovery, validation and legacy summary parity."""

import csv
import json
import subprocess
import sys
from importlib.resources import files
from pathlib import Path
from textwrap import dedent

import pytest
from openpyxl import Workbook, load_workbook

from shoalsim.cli import main
from shoalsim.experiment.milestones import assess_trajectory
from shoalsim.experiment.models import Measurement, MeasurementSeries, Number
from shoalsim.experiment.summary import load_experiment, summarise
from shoalsim.experiment.workbook import POPULATION_COLUMNS
from shoalsim.model.configuration import Configuration
from shoalsim.model.spatial import SpatialGroupSettings, identify_groups
from shoalsim.persistence.analysis_preset import AnalysisPreset
from shoalsim.persistence.preset import Preset
from shoalsim.persistence.recording import RunRecording

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASELINE = PROJECT_ROOT / "data" / "experiments" / "001-baseline"


def _run(
    folder: Path,
    rows: list[tuple[Number | str | None, ...]],
    *,
    schema: int = 8,
    metrics_version: int = 3,
    group_distance: float = 5.0,
    workbook_name: str = "analysis.xlsx",
    headers: tuple[str, ...] = POPULATION_COLUMNS,
) -> None:
    """Create a small versioned experiment run with known measurements.

    :param folder: Run directory to create.
    :param rows: Population data rows in workbook column order.
    :param schema: Workbook export schema version.
    :param metrics_version: Recorded measurement version.
    :param group_distance: Group distance in the input analysis preset.
    :param workbook_name: Name to use for the run analysis workbook.
    :param headers: Population worksheet headings.
    """
    folder.mkdir()
    Preset(Configuration()).save(folder / "simulation.json")
    AnalysisPreset(group_distance=group_distance).save(folder / "analysis.json")
    workbook = Workbook()
    population = workbook.active
    population.title = "Population"
    population.append(headers)
    for row in rows:
        population.append(row)

    metadata = workbook.create_sheet("Metadata")
    metadata.append(("Field", "Value"))
    metadata.append(("Export schema version", schema))
    metadata.append(("Metrics version", str(metrics_version)))
    metadata.append(("Group distance (BL)", 5))
    workbook.save(folder / workbook_name)


def _csv(path: Path) -> list[list[str]]:
    """Read generated or baseline CSV rows for exact presentation comparisons.

    :param path: Summary CSV to read.
    :return: Parsed rows in file order.
    """
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.reader(stream))


def test_cli_matches_baseline_summary(tmp_path: Path) -> None:
    """Reproduce every baseline value from the five original workbooks.

    :param tmp_path: Destination for the regenerated summary.
    """
    actual = tmp_path / "results.csv"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "shoalsim.cli",
            "-E",
            "-s",
            "-f",
            str(BASELINE),
            "-o",
            str(actual),
        ],
        check=True,
    )

    _, *expected_rows = _csv(BASELINE / "results.csv")
    header, *rows = _csv(actual)
    assert header == [
        "Metric",
        "01",
        "02",
        "03",
        "04",
        "05",
        "Mean",
        "Minimum",
        "Maximum",
        "SD",
    ]
    assert rows == expected_rows


def test_summary_weights_runs_equally(tmp_path: Path) -> None:
    """Distinguish strict settling, missing measurements and true zeros.

    :param tmp_path: Experiment root for two non-contiguous runs.
    """
    (tmp_path / "reports").mkdir()
    _run(tmp_path / "12", [(120, 1, 1, 1), (120.5, 0.75, 1, 3)])
    _run(
        tmp_path / "002",
        [(120, 1, 1, 1), (120.5, 0, None, 1), (121, 0.25, 0.5, 2)],
    )
    experiment = load_experiment(tmp_path)

    assert [run.folder.name for run in experiment.runs] == ["002", "12"]
    assert experiment.common_settings["analysis.group_distance"] == 5
    assert experiment.differing_settings["workbook.end (s)"] == (121, 120.5)
    rows = summarise(experiment).rows
    assert rows[0].values == (0.125, 0.75)
    assert rows[0].across_runs == (0.4375, 0.125, 0.75, 0.3125)
    assert rows[3].values == (0.125, 0)
    assert rows[4].values == (0.5, 1)


def test_validate_and_summarise_single_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Accept a custom workbook name and threshold and flag a preset mismatch.

    :param tmp_path: Experiment root containing a single run.
    :param capsys: Captured command-line output.
    """
    _run(
        tmp_path / "9",
        [(0, 1, 1, 1), (0.5, 0.25, 0.5, 2)],
        group_distance=6,
        workbook_name="custom.xlsx",
    )
    command = ["-E", "-f", str(tmp_path), "-as", "custom.xlsx", "-th", "0"]
    assert main([*command, "-v"]) == 0
    assert not (tmp_path / "results.csv").exists()
    output = capsys.readouterr()
    assert "Cross-run comparison requires more than one run." in output.out
    assert "Group distance (BL): workbook 5, preset 6" in output.err

    assert main([*command, "-s"]) == 0
    assert _csv(tmp_path / "results.csv")[1] == [
        "Mean Polarisation",
        "0.2500",
        "0.2500",
        "0.2500",
        "0.2500",
        "0.0000",
    ]


@pytest.mark.parametrize(
    ("rows", "diagnostic"),
    [
        ([(120, 1, 1, 1), (120.5, None, 1, 1)], "no Group-weighted polarisation"),
        ([(121, "n/a", 1, 1)], "invalid Group-weighted polarisation"),
        ([(121, True, 1, 1)], "invalid Group-weighted polarisation"),
        ([(121, 1, 1, 1), (121, 1, 1, 1)], "inconsistent sampling time"),
        ([(121, 1, 1, 1), (122, 1, 1, 1), (124, 1, 1, 1)], "consistent interval"),
        ([("later", 1, 1, 1)], "invalid simulation time"),
    ],
)
def test_invalid_observations(
    tmp_path: Path, rows: list[tuple[Number | str | None, ...]], diagnostic: str
) -> None:
    """Reject invalid inputs with a diagnostic identifying the affected workbook.

    :param tmp_path: Experiment root for the invalid workbook.
    :param rows: Population rows with the invalid input.
    :param diagnostic: Expected problem in the error message.
    """
    _run(tmp_path / "01", rows)
    with pytest.raises(ValueError, match=diagnostic) as error:
        load_experiment(tmp_path)

    assert str(tmp_path / "01" / "analysis.xlsx") in str(error.value)


def test_discovery_and_source_errors(tmp_path: Path) -> None:
    """Report empty experiments, missing presets and ambiguous run identifiers.

    :param tmp_path: Experiment root used to exercise discovery failures.
    """
    with pytest.raises(ValueError, match="no numbered run directories"):
        load_experiment(tmp_path)

    folder = tmp_path / "01"
    folder.mkdir()
    with pytest.raises(ValueError, match="01/simulation.json"):
        load_experiment(tmp_path)

    (tmp_path / "1").mkdir()
    with pytest.raises(ValueError, match="ambiguous run identifiers"):
        load_experiment(tmp_path)


def test_workbook_schema_errors(tmp_path: Path) -> None:
    """Reject unreadable workbooks, unsupported schemas and incorrect units.

    :param tmp_path: Experiment root for exercising workbook validation.
    """
    rows = [(121, 1, 1, 1)]
    run = tmp_path / "01"
    _run(run, rows, schema=99)
    with pytest.raises(ValueError, match="unsupported.*Export schema version"):
        load_experiment(tmp_path)

    _run(tmp_path / "02", rows, headers=(*POPULATION_COLUMNS[:-1], "Distance (m)"))
    run.rename(tmp_path / "reports")
    with pytest.raises(ValueError, match="requires exactly one column"):
        load_experiment(tmp_path)

    (tmp_path / "02" / "analysis.xlsx").write_bytes(b"not an xlsx")
    with pytest.raises(ValueError, match="02/analysis.xlsx.*zip"):
        load_experiment(tmp_path)


def test_incompatible_metrics_versions(tmp_path: Path) -> None:
    """Reject aggregation of runs reporting different measurement versions.

    :param tmp_path: Experiment root containing incompatible workbooks.
    """
    rows = [(121, 1, 1, 1)]
    _run(tmp_path / "01", rows, metrics_version=2)
    _run(tmp_path / "02", rows, metrics_version=3)
    with pytest.raises(ValueError, match="Metrics versions.*01=2.*02=3"):
        load_experiment(tmp_path)


def test_output_does_not_replace_sources_or_existing_results_on_failure(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Preserve original data through a destination alias and validation failure.

    :param tmp_path: Experiment root for the source and destination files.
    :param capsys: Captured command-line output.
    """
    run = tmp_path / "01"
    _run(run, [(121, 0.5, 0.5, 1)])
    source = run / "analysis.xlsx"
    original = source.read_bytes()
    alias = tmp_path / "output.csv"
    alias.symlink_to(source)
    command = ["-E", "-s", "-f", str(tmp_path)]
    assert main([*command, "-o", str(alias)]) == 1
    assert "output path would replace a run file" in capsys.readouterr().err
    assert source.read_bytes() == original

    results = tmp_path / "results.csv"
    results.write_text("previous results", encoding="utf-8")
    assert main([*command, "-th", "121"]) == 1
    assert results.read_text(encoding="utf-8") == "previous results"


def test_cli_reports_baseline_with_traceable_measurements(tmp_path: Path) -> None:
    """Verify baseline findings, worksheet references and embedded report styles.

    :param tmp_path: Destination for the generated HTML and JSON.
    """
    assert (
        main(
            [
                "-E",
                "-an",
                "-f",
                str(BASELINE),
                "--report-folder",
                str(tmp_path),
            ]
        )
        == 0
    )
    report = (tmp_path / "report.html").read_text(encoding="utf-8")
    stylesheet = files("shoalsim").joinpath("assets", "experiment-report.css")
    embedded_styles = report.split("    <style>\n", 1)[1].split("    </style>", 1)[0]
    assert dedent(embedded_styles) == stylesheet.read_text(encoding="utf-8")
    assert "\n  <body>\n    <main>\n      <h1>" in report
    assert "\n              <tr>\n                <th " in report
    assert report.count("<svg ") == 11
    assert "Emergence, aggregation and stability" in report

    result = json.loads((tmp_path / "analysis-results.json").read_bytes())
    assert result["validation"]["run_order"] == ["01", "02", "03", "04", "05"]
    assert "Group dynamics and candidate episodes" in report
    dynamics = result["group_dynamics"][0]
    assert dynamics["initial_observations"] == 21
    recommended = dynamics["recommended"]
    assert recommended["kind"] == "Fragmentation and reintegration"
    assert recommended["inspection_start_s"] == 6.5
    assert recommended["inspection_end_s"] == 10.5
    assert "Suggested visual check in 01/recording.json" in report

    # The linked split and merger retain distinct raw rows. Their group
    # membership evidence can also be reproduced at the recorded snapshot.
    recording = RunRecording.load(BASELINE / dynamics["recording"])
    workbook = load_workbook(BASELINE / result["runs"][0]["sources"]["workbook"])
    try:
        timeline = workbook["Event Timeline"]
        kinds = {timeline.cell(row, 3).value for row in recommended["structural_rows"]}
        assert {"Group split", "Group merger"} <= kinds
        measurement = recommended["measurements"][0]
        groups = workbook["Groups"]
        cells = groups[measurement["row"]]
        headers = tuple(cell.value for cell in groups[1])
        group = dict(zip(headers, (cell.value for cell in cells), strict=True))
    finally:
        workbook.close()

    assert group["Persistent Group ID"] == measurement["group"]
    assert group["Fish"] == measurement["fish"]
    assert group["Simulation time (s)"] == measurement["time_s"]
    member_indices = tuple(map(int, group["Member fish indices"].split(", ")))
    snapshot = next(
        sample
        for sample in recording.samples
        if sample.step == group["Simulation step"]
    )
    components = identify_groups(
        snapshot, recording.config, SpatialGroupSettings(5.0)
    ).components
    assert member_indices in components
    first_run = result["milestones"][0]
    grouped = first_run["trajectories"][0]
    assert grouped["first"] == {"time_s": 3.5, "row": 9}
    assert grouped["episodes"][0]["confirmation"]["time_s"] == 5.5
    assert first_run["group_order"]["events"][0]["onset_s"] == 9.5
    assert first_run["group_order"]["events"][0]["confirmation_s"] == 11.5

    third_run = result["milestones"][2]
    rotation = next(
        item
        for item in third_run["trajectories"]
        if item["measurement"]["field"] == "rotational_order"
    )
    first_order, restored = rotation["episodes"]
    assert first_order["end"]["time_s"] == 92.5
    assert restored["onset"]["time_s"] == 136.5
    assert restored["recovery"]

    full, post = result["windows"]
    assert full["window"]["name"] == "Full run"
    assert post["window"]["start_s"] == 120
    assert not post["window"]["include_start"]
    rotational = next(
        metric
        for metric in post["metrics"]
        if metric["measurement"]["field"] == "rotational_order"
        and metric["measurement"]["basis"] == "Group-weighted"
    )
    assert rotational["runs"][0]["first_sample_s"] == 120.5
    assert rotational["runs"][0]["observation_count"] == 360
    assert rotational["across_run_means"][0] == pytest.approx(0.77705, abs=0.000005)
    assert rotational["finding"]["minimum_runs"] == ["04"]
    assert rotational["finding"]["maximum_runs"] == ["05"]

    run = result["runs"][0]
    series = next(
        item
        for item in run["series"]
        if item["measurement"] == rotational["measurement"]
    )
    workbook = load_workbook(BASELINE / run["sources"]["workbook"], read_only=True)
    try:
        sheet = workbook[series["sheet"]]
        column = next(sheet.values).index(series["column"]) + 1
        sample = series["times"].index(120.5)
        assert (
            sheet.cell(series["rows"][sample], column).value == series["values"][sample]
        )
    finally:
        workbook.close()


def test_cli_reports_empty_windows_and_preserves_zero(tmp_path: Path) -> None:
    """Keep unavailable statistics distinct from valid zero measurements.

    :param tmp_path: Experiment root for two runs ending before settling.
    """
    _run(tmp_path / "02", [(0, 0, None, 2), (0.5, 0.5, None, 3)])
    _run(tmp_path / "07", [(0, 1, 1, 1), (0.5, 1, 1, 1)])
    assert (
        main(
            [
                "-E",
                "-an",
                "-f",
                str(tmp_path),
                "--window-start",
                "0",
                "--window-end",
                "0",
            ]
        )
        == 0
    )

    path = tmp_path / "experiment-analysis" / "analysis-results.json"
    full, post, custom = json.loads(path.read_bytes())["windows"]
    assert full["metrics"][0]["across_run_means"][0] == 0.625
    assert full["metrics"][1]["runs"][0]["statistics"] is None
    assert post["metrics"][0]["runs"][0]["sample_count"] == 0
    assert post["metrics"][0]["finding"] is None
    assert custom["metrics"][0]["runs"][0]["statistics"] == [0, 0, 0, 0]
    assert not (tmp_path / "results.csv").exists()


def test_milestones_distinguish_dips_losses_recovery_and_missing_data() -> None:
    """Preserve onset evidence and split established order at an undefined reading."""
    values = (0.7, 0.8, 0.4, 0.5, 0.4, 0.3, 0.7, 0.8, None, 0.8, 0.9)
    series = MeasurementSeries(
        Measurement("polarisation", "Polarisation", "unitless", "Group-weighted"),
        "Population",
        "Group-weighted polarisation (unitless)",
        tuple(range(len(values))),
        tuple(range(2, len(values) + 2)),
        values,
    )

    result = assess_trajectory(series, 0.7, 0.5, 1.0)
    established, recovered, after_gap = result.episodes
    assert result.status == "established"
    assert result.first.time_s == 0
    assert result.unavailable_samples == 1
    assert established.confirmation.time_s == 1
    assert established.end.time_s == 4
    assert established.loss_confirmation.time_s == 5
    assert established.end_reason == "confirmed loss"
    assert recovered.recovery
    assert recovered.end.time_s == 7
    assert recovered.end_reason == "missing data"
    assert not after_gap.recovery
    assert after_gap.end_reason == "recording end"


def test_milestone_settings_are_reported_and_empty_evidence_stays_unavailable(
    tmp_path: Path,
) -> None:
    """Distinguish a threshold crossed once, a failed crossing and missing values.

    :param tmp_path: Experiment containing two recorded observations.
    """
    _run(tmp_path / "01", [(0, 0.75, None, 1), (0.5, 0.4, None, 1)])
    assert (
        main(
            [
                "-E",
                "-an",
                "-f",
                str(tmp_path),
                "--order-threshold",
                "0.75",
                "--milestone-persistence",
                "0.5",
            ]
        )
        == 0
    )

    output = tmp_path / "experiment-analysis" / "analysis-results.json"
    report = json.loads(output.read_bytes())
    assert report["milestone_settings"]["establishment"] == 0.75
    assert report["milestone_settings"]["persistence_s"] == 0.5
    run = report["milestones"][0]
    polarisation, rotation = run["trajectories"]
    assert polarisation["status"] == "not_sustained"
    assert polarisation["first"]["time_s"] == 0
    assert rotation["status"] == "unavailable"
    assert rotation["first"] is None
    assert run["final_structure"] is None
    assert run["group_order"] is None


def test_cli_groups_linked_timeline_rows_and_retains_distinct_statuses(
    tmp_path: Path,
) -> None:
    """Distinguish reintegration, independent order and unresolved end evidence.

    :param tmp_path: Experiment root for a synthetic typed timeline.
    """
    run = tmp_path / "01"
    _run(run, [(time, 0.6, 0.7, 1) for time in range(6)])
    path = run / "analysis.xlsx"
    workbook = load_workbook(path)
    timeline = workbook.create_sheet("Event Timeline")
    for row in (
        ("Time (s)", "Step", "Event Type", "Event description"),
        (0, 0, "Group formation", "Initial sample · G1 · 6 fish · Confirmed"),
        (1, 20, "Group split", "G1 → G1, G2 · 6 fish · Confirmed"),
        (1, 20, "Individual transfer", "G1 → G2 · 3 fish, 3 persisted · Confirmed"),
        (1, 20, "Group formation", "G3 · 2 fish · Transient"),
        (2, 40, "Rotational Order Established", "G2 · Confirmed at 3 s (step 60)"),
        (2, 40, "Rotational Order Lost", "G9 · Confirmed at 3 s (step 60)"),
        (3, 60, "Group merger", "G1, G2 → G1 · 6 fish · Confirmed"),
        (5, 100, "Group split", "G1 → G1, G4 · 6 fish · Unverified"),
    ):
        timeline.append(row)

    workbook.save(path)
    workbook.close()
    assert main(["-E", "-an", "-f", str(tmp_path)]) == 0
    report_path = tmp_path / "experiment-analysis" / "analysis-results.json"
    result = json.loads(report_path.read_bytes())["group_dynamics"][0]
    assert result["initial_observations"] == 1
    assert result["confirmed_lifecycle_count"] == 1
    assert result["confirmed_lifecycle_per_minute"] == 12
    assert result["reintegration_count"] == 1
    assert len(result["episodes"]) == 4
    linked = result["recommended"]
    assert linked["structural_rows"] == [3, 4, 8]
    assert linked["rotation_rows"] == [6]
    assert linked["inspection_start_s"] == 0
    assert linked["inspection_end_s"] == 5
    assert linked["measurements"] == []
    assert result["timeline"][1]["check_s"] == 2
    assert result["timeline"][-1]["check_s"] is None
    assert result["episodes"][-1]["status"] == "Unverified"
    assert result["episodes"][-1]["ends_at_recording_boundary"]
    assert any(item["status"] == "Transient" for item in result["episodes"])
    assert any(
        item["kind"] == "Order transition" and item["rotation_rows"] == [7]
        for item in result["episodes"]
    )
