"""Verify fixed membership, cohort measurements and analysis exports."""

import csv
import json
from dataclasses import replace
from pathlib import Path

import pytest

from shoalsim.analysis.cohort import interval_samples, measure_cohort
from shoalsim.analysis.measurement import measure
from shoalsim.cli import main
from shoalsim.model.configuration import Boundary
from shoalsim.persistence.recording import RunRecording

BASELINE = Path(__file__).resolve().parents[1] / "data/experiments/001-baseline/03"


def test_baseline_group_cohort(tmp_path: Path) -> None:
    """Follow the same 44 fish during the G4 to G56 transition.

    :param tmp_path: Output directory for each selection method.
    """
    common = [
        "-a",
        "-co",
        "-rr",
        str(BASELINE / "recording.json"),
        "-as",
        str(BASELINE / "analysis.xlsx"),
        "-st",
        "110.5",
        "-en",
        "111.5",
    ]
    group = tmp_path / "group.csv"
    assert main([*common, "-gr", "G56", "--snapshot", "111.5", "-op", str(group)]) == 0
    with group.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))

    assert [float(row["time_s"]) for row in rows] == [110.5, 111.0, 111.5]
    assert [int(row["cohort_size"]) for row in rows] == [44] * 3
    assert [round(float(row["rotational_order"]), 3) for row in rows] == [
        0.779,
        0.754,
        0.754,
    ]
    assert [json.loads(row["group_counts"]) for row in rows] == [
        {"G4": 44},
        {"G4": 44},
        {"G56": 44},
    ]
    metadata = json.loads(group.with_suffix(".json").read_text(encoding="utf-8"))
    ids = metadata["fish_ids"]
    assert len(ids) == len(set(ids)) == 44
    for name, selection in (
        ("explicit", ["-fi", ",".join(map(str, reversed(ids)))]),
        ("file", ["-ff", str(group.with_suffix(".fish.txt"))]),
    ):
        output = tmp_path / f"{name}.csv"
        assert main([*common, *selection, "-op", str(output)]) == 0
        assert output.read_bytes() == group.read_bytes()

    earlier = [*common[:-2], "-en", "111.0"]
    assert main([*earlier, "-gr", "G56", "--snapshot", "111.5", "-op", str(group)]) == 0


def test_population_cohort_matches_standard_measurement() -> None:
    """Match the whole-population metrics and preserve undefined context."""
    recording = RunRecording.load(BASELINE / "recording.json")
    recording = replace(
        recording, config=replace(recording.config, boundary=Boundary.ENCLOSED)
    )
    samples = interval_samples(recording, 0, 0)
    members = tuple(range(recording.config.population))
    result = measure_cohort(recording, samples, members, 1)
    assert len(result) == 1
    assert result[0].metrics == measure(samples[0], recording.config, 1)
    assert result[0].groups is None
    with pytest.raises(ValueError, match="no recorded samples"):
        interval_samples(recording, 0.1, 0.2)

    with pytest.raises(ValueError, match="outside recorded time"):
        interval_samples(recording, -1, 0)

    with pytest.raises(ValueError, match="unique fish IDs"):
        measure_cohort(recording, samples, (0, 0), 1)
