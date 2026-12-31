"""Exercise experiment interpretation with recorded and synthetic data."""

import json
from pathlib import Path

import pytest

from shoalsim.cli import main
from shoalsim.experiment.comparison import compare_runs
from shoalsim.experiment.milestones import MilestoneSettings
from shoalsim.experiment.models import (
    ExperimentInput,
    Measurement,
    MeasurementSeries,
    RunInput,
)
from shoalsim.experiment.report import export_report
from shoalsim.interpretation import export_interpretation
from shoalsim.interpretation.evidence import load_evidence
from shoalsim.interpretation.findings import level
from shoalsim.interpretation.rules import interpret
from shoalsim.interpretation.synthesis import synthesise
from shoalsim.model.configuration import Configuration
from shoalsim.persistence.analysis_preset import AnalysisPreset
from shoalsim.persistence.preset import Preset

BASELINE = (
    Path(__file__).resolve().parents[1]
    / "data/experiments/001-baseline/experiment-analysis/analysis-results.json"
)


def test_baseline_evidence_and_replay() -> None:
    """Derive the guide's baseline evidence and requested replay from source results."""
    evidence = load_evidence(BASELINE)
    findings = interpret(evidence)
    assert findings == interpret(evidence)
    by_scope = {(item.rule, item.scope): item for item in findings}
    summary = by_scope["experiment-milestone-summary/v1", "Aggregation"]
    assert "5/5" in summary.observation
    assert "2.5–3.5 s" in summary.observation
    assert (
        "11–243 s"
        in by_scope[
            "experiment-milestone-summary/v1", "Dominant-group formation"
        ].observation
    )
    assert "239.5 s" in by_scope["joint-spatial-structure/v1", "Run 02"].observation
    assert (
        "5/5"
        in by_scope[
            "experiment-milestone-summary/v1", "Group-weighted rotational order"
        ].observation
    )
    assert (
        "0/5"
        in by_scope[
            "experiment-milestone-summary/v1", "Group-weighted polarisation"
        ].observation
    )

    status = by_scope[
        "established-spans/v1", "Run 03 · Rotational order (Group-weighted)"
    ]
    assert "confirmed loss" in status.observation
    assert "recovery confirmed at 138.5 s" in status.observation
    assert "lower variation" in status.interpretation

    for group, other in (("G3", "G37"), ("G37", "G3")):
        episode = by_scope["representative-lifecycle/v1", f"Run 01 · {group}"]
        assert "6 linked structural rows" in episode.observation
        assert f"{group} at " in episode.observation
        assert f"{other} at " not in episode.observation
        assert episode.investigation is not None
        assert episode.investigation.intervals == (("01", 6.5, 10.5),)

    stats = by_scope[
        "window-equal-run-statistics/v1", "Rotational order (Group-weighted, unitless)"
    ]
    assert all(
        value in stats.observation
        for value in ("0.69739", "0.77705", "0.06428", "0.0416")
    )
    basis = by_scope[
        "matched-order-bases/v1", "Run 05 · Post-Settling · Rotational order"
    ]
    assert all(value in basis.observation for value in ("0.82839", "0.8287", "0.09479"))
    assert "weak whole-population counterpart" in basis.interpretation

    pair = by_scope[
        "similar-means-different-histories/v1",
        "Runs 01 and 03 · Rotational order (Group-weighted)",
    ]
    assert "84 s" in pair.observation and "136.5 s" in pair.observation


def test_baseline_synthesis() -> None:
    """Retain contrasting baseline outcomes with compact, actionable evidence."""
    evidence = load_evidence(BASELINE)
    findings = interpret(evidence)
    report = synthesise(evidence, findings)
    assert report == synthesise(evidence, findings)
    assert len(report.findings) < len(findings) / 4
    assert all(
        row.source and row.rule in report.evaluated_rules for row in report.findings
    )
    by_scope = {item.scope: item for item in report.findings}
    assert "2.5–3.5 s" in by_scope["Grouped fish"].observation
    assert "Recovered (05)" in by_scope["Largest group"].interpretation
    assert "Crossed without confirmation (04)" in (
        by_scope["Group-weighted polarisation"].interpretation
    )
    assert "Confirmed loss (03, 04)" in (
        by_scope["Group-weighted rotational order"].interpretation
    )
    assert "5/5" in by_scope["Local rotation"].observation
    assert "9.2–13.2" in by_scope["Candidate activity"].observation
    assert "7–10 s" in by_scope["Run 01 · G3, G37"].observation
    assert 5 <= len(report.investigations) <= 8
    intervals = {
        interval for review, _ in report.investigations for interval in review.intervals
    }
    assert {
        ("01", 6.5, 10.5),
        ("02", 3.5, 243),
        ("03", 92.5, 138.5),
        ("04", 132.5, 173),
        ("05", 120.5, 300),
    } <= intervals


def test_cli_uses_existing_json_and_preserves_analysis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resolve default and relative explicit folders without reading workbooks.

    :param tmp_path: Experiment and separate report directories.
    :param monkeypatch: Fixture for setting the CLI invocation directory.
    """
    root = tmp_path / "experiment"
    default = root / "experiment-analysis"
    default.mkdir(parents=True)
    source = default / BASELINE.name
    original = BASELINE.read_bytes()
    source.write_bytes(original)
    assert main(["-e", "-i", "-ef", str(root)]) == 0
    output = default / "interpretation.html"
    text = output.read_text("utf-8")
    assert text.count('href="analysis-results.json"') == 1
    assert "Source details" not in text
    assert 'href="report.html"' not in text
    assert text.index("Experiment Overview and Validity") < text.index(
        "Headline Findings"
    )
    assert "Evidence references" in text
    assert "<p>Source experiment 001-baseline.</p>" in text
    assert "nav, .references {display: none}" in text
    assert "Run-level measurements" not in text
    assert "239.5 s" in text and "0.82839" in text
    assert {file.name for file in default.iterdir()} == {
        "analysis-results.json",
        "interpretation.html",
    }

    explicit = tmp_path / "explicit"
    explicit.mkdir()
    (explicit / source.name).write_bytes(original)
    analytical = explicit / "report.html"
    analytical.write_text("existing quantitative report", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    arguments = ["-e", "--interpretation", "-ef", "experiment", "-rf", "explicit"]
    assert main(arguments) == 0
    report = explicit / output.name
    rendered = report.read_bytes()
    assert b'href="report.html"' in rendered
    assert main(arguments) == 0
    assert report.read_bytes() == rendered
    assert analytical.read_text("utf-8") == "existing quantitative report"
    assert source.read_bytes() == (explicit / source.name).read_bytes() == original


@pytest.mark.parametrize(
    "option", ["--analyse", "-va", "-th=0", "-ot=0", "-as=analysis.xlsx"]
)
def test_cli_rejects_analysis_options(tmp_path: Path, option: str) -> None:
    """Require independent operation with the historical settings.

    :param tmp_path: Experiment folder argument.
    :param option: Incompatible analysis option.
    """
    with pytest.raises(SystemExit) as error:
        main(["-e", "-i", "-ef", str(tmp_path), option])

    assert error.value.code == 2


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"schema_version": 2}, "schema_version"),
        ({"analyser_version": 5}, "analyser_version"),
        ({"time_unit": "ms"}, "time_unit"),
        ({"settling_threshold_s": float("nan")}, "finite"),
        ({"milestones": []}, "run references"),
    ],
)
def test_invalid_results_preserve_existing_report(
    tmp_path: Path, change: dict[str, object], message: str
) -> None:
    """Reject unsupported or inconsistent source evidence before publication.

    :param tmp_path: Isolated report directory.
    :param change: Deliberate source mutation.
    :param message: Diagnostic fragment.
    """
    source = json.loads(BASELINE.read_bytes())
    source.update(change)
    (tmp_path / BASELINE.name).write_text(json.dumps(source), encoding="utf-8")
    output = tmp_path / "interpretation.html"
    output.write_text("previous report", encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        export_interpretation(tmp_path)

    assert output.read_text("utf-8") == "previous report"


def test_cli_missing_and_malformed_input(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Report actionable diagnostics and avoid creating outputs.

    :param tmp_path: Empty experiment location.
    :param capsys: Captured CLI messages.
    """
    arguments = ["-e", "-i", "-ef", str(tmp_path), "-rf", str(tmp_path)]
    assert main(arguments) == 1
    assert "Run experiment analysis" in capsys.readouterr().err
    (tmp_path / BASELINE.name).write_text("{", encoding="utf-8")
    assert main(arguments) == 1
    assert "Invalid analysis results" in capsys.readouterr().err
    assert not (tmp_path / "interpretation.html").exists()


def test_single_run_with_missing_measurements_and_historical_settings(
    tmp_path: Path,
) -> None:
    """Interpret an aligned run with a data gap and unavailable rotation.

    :param tmp_path: Isolated experiment and report directory.
    """
    folder = tmp_path / "27"
    values = (0.8, 0.8, None, 0.8, 0.9, 0.8)
    measure = Measurement("polarisation", "Polarisation", "unitless", "Group-weighted")
    series = MeasurementSeries(
        measure,
        "Population",
        "Polarisation",
        tuple(range(6)),
        tuple(range(2, 8)),
        values,
    )
    run = RunInput(
        folder,
        folder / "analysis.xlsx",
        Preset(Configuration()),
        AnalysisPreset(),
        8,
        None,
        0,
        5,
        1,
        (series,),
        {},
        {},
        (),
    )
    analysis = compare_runs(
        ExperimentInput(1, (run,), {}, {}),
        milestone_settings=MilestoneSettings(
            establishment=0.8, loss=0.6, persistence_s=1
        ),
    )
    _, results = export_report(analysis, tmp_path, tmp_path / "report")
    document = json.loads(results.read_bytes())
    document["validation"]["excluded_runs"] = ["25"]
    document["runs"][0]["warnings"] = ["Recovered metadata"]
    document["statistics_order"].reverse()
    for window in document["windows"]:
        for metric in window["metrics"]:
            metric["runs"][0]["statistics"].reverse()

    results.write_text(json.dumps(document), encoding="utf-8")
    evidence = load_evidence(results)
    findings = interpret(evidence)
    assert all(item.rule != "window-equal-run-statistics/v1" for item in findings)
    assert any("Recorded exclusions: 25" in item.observation for item in findings)
    assert any("Recovered metadata" in item.observation for item in findings)
    assert any("Entry ≥ 0.8" in item.observation for item in findings)
    assert any("missing data" in item.observation for item in findings)
    assert not any("confirmed loss at" in item.observation for item in findings)
    assert any(
        "No available paired order samples" in item.observation for item in findings
    )
    assert any("Mean 0.82" in item.observation for item in findings)
    selected = synthesise(evidence, findings).findings
    assert any("Recorded exclusions: 25" in item.observation for item in selected)
    assert any("Recovered metadata" in item.observation for item in selected)
    assert any(
        "Span ended with missing data (27)" in item.interpretation for item in selected
    )
    assert any(
        "Unavailable (27)" in item.interpretation
        for item in selected
        if item.scope == "Group-weighted rotational order"
    )


@pytest.mark.parametrize(
    ("value", "expected"), [(0.499, "low"), (0.5, "intermediate"), (0.7, "high")]
)
def test_joint_order_threshold_boundaries(value: float, expected: str) -> None:
    """Keep intermediate values distinct at the historical loss boundary.

    :param value: Unitless order measurement.
    :param expected: Expected interpretation class.
    """
    assert level(value, 0.7, 0.5) == expected


def test_unmatched_conditions_suppress_history_comparison(tmp_path: Path) -> None:
    """Qualify comparative findings when recording cadence and settings differ.

    :param tmp_path: Isolated copy of baseline evidence.
    """
    source = json.loads(BASELINE.read_bytes())
    source["validation"]["differing_settings"]["analysis.group_distance"] = [
        5,
        5,
        6,
        6,
        6,
    ]
    source["runs"][0]["sample_interval_s"] = None
    path = tmp_path / BASELINE.name
    path.write_text(json.dumps(source), encoding="utf-8")
    evidence = load_evidence(path)
    findings = interpret(evidence)
    assert not any(
        item.rule == "similar-means-different-histories/v1" for item in findings
    )
    assert any("analysis.group_distance" in item.observation for item in findings)
    assert any("comparison limits" in item.interpretation for item in findings)
    selected = synthesise(evidence, findings).findings
    assert any("analysis.group_distance" in item.observation for item in selected)
    assert any("comparison limits" in item.interpretation for item in selected)
    assert not any(
        item.rule == "similar-means-different-histories/v1" for item in selected
    )


def test_output_rejects_analysis_alias(tmp_path: Path) -> None:
    """Keep original analysis output when interpretation aliases it.

    :param tmp_path: Existing report folder with an aliased output.
    """
    (tmp_path / BASELINE.name).write_bytes(BASELINE.read_bytes())
    analytical = tmp_path / "report.html"
    analytical.write_text("original analysis", encoding="utf-8")
    (tmp_path / "interpretation.html").symlink_to(analytical)
    with pytest.raises(ValueError, match="regular file"):
        export_interpretation(tmp_path)

    assert analytical.read_text("utf-8") == "original analysis"
