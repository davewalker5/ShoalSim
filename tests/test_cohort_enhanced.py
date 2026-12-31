"""Exercise the cohort workflow against known geometry and the original run."""

import csv
import json
from collections.abc import Sequence
from dataclasses import replace
from itertools import pairwise
from math import atan2, cos, degrees, hypot, radians, sin
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pytest

from shoalsim.analysis.cohort import measure_cohort
from shoalsim.analysis.cohort_movement import (
    measure_movement,
    theoretical_turning_radius,
)
from shoalsim.cli import main
from shoalsim.model.configuration import Boundary, Configuration
from shoalsim.model.state import Snapshot
from shoalsim.persistence.recording import RunRecording

_BASELINE = Path(__file__).resolve().parents[1] / "data/experiments/001-baseline/01"
_SVG = "{http://www.w3.org/2000/svg}"


def _recording(
    positions: Sequence[Sequence[tuple[float, float]]],
    steps: Sequence[int],
    speed: float = 5,
    boundary: Boundary = Boundary.PERIODIC,
    interval: int = 1,
) -> RunRecording:
    """Make a controlled recording of an already identified cohort.

    :param positions: Positions for each fish at each sample, in BL.
    :param steps: Simulation steps on a one-second timestep.
    :param speed: Configured speed in BL/s.
    :param boundary: Arena boundary condition.
    :param interval: Largest expected step interval.
    :return: Recording with a 100 BL square arena and east-facing fish.
    """
    population = len(positions[0])
    config = Configuration(
        population=population,
        width=100,
        height=100,
        time_step=1,
        speed=speed,
        boundary=boundary,
    )
    samples = tuple(
        Snapshot(np.array(sample, dtype=float), np.zeros(population), step)
        for sample, step in zip(positions, steps, strict=True)
    )
    return RunRecording(config, interval, samples, False)


def test_periodic_straddle_and_crossing() -> None:
    """Preserve a compact pair's spacing and centroid velocity across the seam."""
    recording = _recording(
        [[(98, 20), (2, 20)], [(1, 20), (5, 20)], [(4, 20), (8, 20)]],
        [0, 1, 2],
    )
    samples = measure_cohort(recording, recording.samples, (0, 1), 1)
    assert [sample.centre for sample in samples] == [(100, 20), (103, 20), (106, 20)]
    assert [sample.pair_separation_bl for sample in samples] == [4] * 3
    assert [sample.metrics.radius_of_gyration for sample in samples] == [2] * 3
    assert [sample.trajectory_segment for sample in samples] == [1] * 3
    movement, turns = measure_movement(samples)
    assert [interval.vx_bl_per_s for interval in movement] == [3, 3]
    assert turns[0].rate_deg_per_s == 0
    assert recording.samples[0].positions[1, 0] == 2


def test_non_periodic_and_local_periodic_geometry() -> None:
    """Use raw enclosed coordinates and agree on ordinary compact geometry."""
    recording = _recording(
        [[(98, 20), (2, 20)], [(2, 20), (5, 20)]],
        [0, 1],
        boundary=Boundary.ENCLOSED,
    )
    enclosed = measure_cohort(recording, recording.samples, (0, 1), 1)
    assert enclosed[0].centre == (50, 20)
    assert enclosed[0].pair_separation_bl == 96
    assert enclosed[0].metrics.radius_of_gyration == 48
    periodic = replace(
        recording, config=replace(recording.config, boundary=Boundary.PERIODIC)
    )
    local = measure_cohort(periodic, periodic.samples[1:], (0, 1), 1)[0]
    assert local == enclosed[1]


def test_ambiguous_periodic_geometry_and_displacement() -> None:
    """Withhold ambiguous quantities while preserving intrinsic spacing and headings."""
    recording = _recording(
        [[(0, 20), (45, 20), (80, 20)], [(1, 20), (5, 20), (8, 20)]],
        [0, 1],
    )
    first, second = measure_cohort(recording, recording.samples, (0, 1, 2), 1)
    assert first.spatial_issue
    assert first.centre == (None, None)
    assert first.metrics.radius_of_gyration is None
    assert first.metrics.rotational_order is None
    assert first.metrics.mean_nearest_neighbour_distance == 25
    assert first.metrics.polarisation == 1
    assert second.centre == pytest.approx((14 / 3, 20))
    movement, _ = measure_movement([first, second])
    assert movement[0].dx_bl is None

    sparse = _recording([[(95, 10)], [(45, 10)], [(46, 10)]], [0, 1, 2], speed=50)
    observations = measure_cohort(sparse, sparse.samples, (0,), 1)
    movement, turns = measure_movement(observations)
    assert [row.trajectory_segment for row in observations] == [1, 2, 2]
    assert "multiple periodic displacements" in movement[0].issue
    assert movement[0].displacement_speed_bl_per_s is None
    assert movement[1].vx_bl_per_s == 1
    assert turns[0].rate_deg_per_s is None
    assert observations[0].metrics.mean_nearest_neighbour_distance is None


def test_periodic_uses_speed_bound_and_consistent_cohort_shift() -> None:
    """Reject impossible or conflicting translations even if samples are compact."""
    recording = _recording(
        [[(0, 20), (40, 20)], [(98, 20), (48, 20)]], [0, 1], speed=15
    )
    samples = measure_cohort(recording, recording.samples, (0, 1), 1)
    assert samples[1].spatial_issue
    incompatible = _recording(
        [[(99, 20), (40, 20)], [(98, 20), (51, 20)]], [0, 1], speed=20
    )
    samples = measure_cohort(incompatible, incompatible.samples, (0, 1), 1)
    assert samples[1].spatial_issue is None
    assert "different image shifts" in samples[1].interval_issue
    impossible = replace(incompatible, config=replace(incompatible.config, speed=5))
    samples = measure_cohort(impossible, impossible.samples, (0, 1), 1)
    assert "exceeds configured travel bound" in samples[1].interval_issue


def test_course_uses_elapsed_time_and_breaks_at_stationary_sample() -> None:
    """Unwrap a two-degree turn and time it between unequal interval midpoints."""
    start = (50, 50)
    next_x = start[0] + cos(radians(179))
    next_y = start[1] + sin(radians(179))
    last = (next_x + 2 * cos(radians(-179)), next_y + 2 * sin(radians(-179)))
    recording = _recording(
        [[start], [(next_x, next_y)], [last], [last], [(last[0] + 1, last[1])]],
        [0, 1, 3, 4, 5],
        boundary=Boundary.ENCLOSED,
        interval=2,
    )
    samples = measure_cohort(recording, recording.samples, (0,), 1)
    movement, turns = measure_movement(samples)
    assert [row.midpoint_s for row in movement] == [0.5, 2, 3.5, 4.5]
    assert movement[1].displacement_speed_bl_per_s == pytest.approx(1)
    assert movement[1].course_deg == pytest.approx(-179)
    assert movement[1].unwrapped_course_deg == pytest.approx(181)
    assert turns[0].midpoint_s == 1.25
    assert turns[0].rate_deg_per_s == pytest.approx(2 / 1.5)
    assert movement[2].displacement_speed_bl_per_s == 0
    assert movement[2].course_deg is None
    assert movement[3].unwrapped_course_deg == 0
    assert all(turn.rate_deg_per_s is None for turn in turns[1:])


def test_course_breaks_at_half_turn_and_recording_gap() -> None:
    """Record course on either side of a half-turn and withhold its signed rate."""
    recording = _recording(
        [[(20, 20)], [(21, 20)], [(20, 20)], [(21, 20)], [(22, 20)]],
        [0, 1, 2, 4, 5],
        boundary=Boundary.ENCLOSED,
    )
    movement, turns = measure_movement(
        measure_cohort(recording, recording.samples, (0,), 1)
    )
    assert [row.course_segment for row in movement] == [1, 2, None, 3]
    assert [row.course_deg for row in movement] == [0, 180, None, 0]
    assert all(turn.rate_deg_per_s is None for turn in turns)
    assert "half-turn" in turns[0].issue
    assert movement[2].issue == "gap in recorded samples"
    assert theoretical_turning_radius(replace(recording.config, turn_rate=0)) is None
    assert theoretical_turning_radius(replace(recording.config, speed=0)) is None


def _rows(path: Path) -> list[dict[str, str]]:
    """Read a numerical cohort export by its column names.

    :param path: Cohort CSV path.
    :return: Rows in written order.
    """
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


@pytest.mark.parametrize("name", ["g37", "g3"])
def test_baseline_run_01(name: str, tmp_path: Path) -> None:
    """Reproduce full-precision sample results, movement and matching chart exports.

    :param name: Reference cohort stem in its published cohort directory.
    :param tmp_path: Destination for the ephemeral CLI outputs.
    """
    output = tmp_path / f"{name}.csv"
    cohort_dir = _BASELINE / f"{name}-cohort"
    selection = (
        ["--group", "G37", "--snapshot", "7"]
        if name == "g37"
        else ["--fish-file", str(cohort_dir / f"{name}.fish.txt")]
    )
    args = [
        "--analyse",
        "--cohort",
        "--run-recording",
        str(_BASELINE / "recording.json"),
        "--analysis-spreadsheet",
        str(_BASELINE / "analysis.xlsx"),
        "--start",
        "6.5",
        "--end",
        "10.5",
        "--output",
        str(output),
        *selection,
    ]
    assert main(args) == 0
    rows = _rows(output)
    reference = _rows(cohort_dir / f"{name}.csv")
    for observed, expected in zip(rows, reference, strict=True):
        for field in (
            "time_s",
            "cohort_size",
            "polarisation",
            "rotational_order",
            "mean_nearest_neighbour_distance",
            "radius_of_gyration",
            "mean_speed",
            "close_encounters",
            "centroid_x_bl",
            "centroid_y_bl",
        ):
            assert float(observed[field]) == pytest.approx(
                float(expected[field]), abs=1e-11
            )

        assert json.loads(observed["group_counts"]) == json.loads(
            expected["group_counts"]
        )
        assert observed["spatially_unwrapped"] == "0"

    movement = _rows(output.with_suffix(".movement.csv"))
    for interval, (first, second) in zip(movement, pairwise(reference), strict=True):
        dx = float(second["centroid_x_bl"]) - float(first["centroid_x_bl"])
        dy = float(second["centroid_y_bl"]) - float(first["centroid_y_bl"])
        assert float(interval["course_deg"]) == pytest.approx(degrees(atan2(dy, dx)))
        assert float(interval["displacement_speed_bl_per_s"]) == pytest.approx(
            hypot(dx, dy) / 0.5
        )

    meta = json.loads(output.with_suffix(".json").read_text())
    summary = meta["summary"]
    transitions = summary["membership_transitions"]
    assert summary["theoretical_continuous_turning_radius_bl"] == pytest.approx(
        54 / (7 * np.pi)
    )
    assert len(meta["outputs"]["charts"]) == (4 if name == "g37" else 3)
    for chart in meta["outputs"]["charts"].values():
        assert ElementTree.parse(tmp_path / chart).getroot().tag == f"{_SVG}svg"

    trajectory = ElementTree.parse(output.with_suffix(".trajectory.svg"))
    markers = trajectory.findall(f".//{_SVG}circle")
    assert sum(marker.find(f"{_SVG}title") is not None for marker in markers) == len(
        reference
    )
    assert sum(marker.get("class") == "change" for marker in markers) == len(
        transitions
    )
    if name == "g37":
        assert [transition["observed_at_s"] for transition in transitions] == [7, 9.5]
        assert json.loads(rows[1]["group_assignments"]) == {"26": "G37", "92": "G37"}
        assert float(rows[0]["pair_separation_bl"]) == pytest.approx(1.1886580984180375)
        assert float(rows[0]["pair_heading_difference_deg"]) == pytest.approx(
            1.86, abs=0.01
        )
        turns = _rows(output.with_suffix(".turning.csv"))
        assert [float(row["rate_deg_per_s"]) for row in turns[:3]] == pytest.approx(
            [-70] * 3
        )
        assert float(turns[0]["midpoint_s"]) == 7.0
    else:
        assert transitions == []
        copy = tmp_path / "repeat.csv"
        assert (
            main([*args, "--output", str(copy), "--cohort-chart-format", "none"]) == 0
        )
        assert not copy.with_suffix(".organisation.svg").exists()
        for suffix in (".csv", ".movement.csv", ".turning.csv"):
            assert (
                output.with_suffix(suffix).read_bytes()
                == copy.with_suffix(suffix).read_bytes()
            )


def test_cli_rejects_incomplete_recording(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Reject missing recorded fish before publishing any cohort output.

    :param tmp_path: Directory for the incomplete recording and requested output.
    :param capsys: Captured command-line diagnostics.
    """
    recording_path = tmp_path / "incomplete.json"
    data = json.loads((_BASELINE / "recording.json").read_text())
    data["samples"][13]["fish"].pop()
    recording_path.write_text(json.dumps(data))
    output = tmp_path / "cohort.csv"
    assert (
        main(
            [
                "--analyse",
                "--cohort",
                "--run-recording",
                str(recording_path),
                "--fish-ids",
                "99",
                "--start",
                "6.5",
                "--end",
                "7",
                "--output",
                str(output),
            ]
        )
        == 1
    )
    assert "step 130 for fish IDs [99]" in capsys.readouterr().err
    assert sorted(tmp_path.iterdir()) == [recording_path]
