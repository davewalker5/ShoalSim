"""Verify shared cohort geometry, finite-interval attribution and CLI exports."""

import csv
import json
from collections.abc import Sequence
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pytest

from shoalsim.analysis.cohort_comparison import (
    Comparison,
    compare_cohorts,
)
from shoalsim.analysis.cohort_comparison_summary import (
    cumulative_contributions,
    distance_extreme,
    summarise_period,
)
from shoalsim.cli import main
from shoalsim.model.configuration import Boundary, Configuration
from shoalsim.model.state import Snapshot
from shoalsim.persistence.recording import RunRecording

_BASELINE = Path(__file__).resolve().parents[1] / "data/experiments/001-baseline/01"
_SVG = "{http://www.w3.org/2000/svg}"


def _recording(
    positions: Sequence[Sequence[tuple[float, float]]],
    *,
    steps: Sequence[int] | None = None,
    boundary: Boundary = Boundary.ENCLOSED,
    speed: float = 5.0,
    interval: int = 1,
    attraction_radius: float = 15,
) -> RunRecording:
    """Build a 100 BL square recording with controlled fish positions.

    :param positions: Recorded Cartesian positions in BL, in stable fish order.
    :param steps: Recorded steps on a one-second time grid, defaulting to consecutive.
    :param boundary: Arena boundary condition.
    :param speed: Configured travel bound in BL/s.
    :param interval: Nominal sample interval in simulation steps.
    :param attraction_radius: Outer attraction threshold in BL.
    :return: Synthetic recording with identical fish headings.
    """
    population = len(positions[0])
    config = Configuration(
        population=population,
        width=100,
        height=100,
        time_step=1,
        boundary=boundary,
        speed=speed,
        attraction_radius=attraction_radius,
    )
    steps = range(len(positions)) if steps is None else steps
    samples = tuple(
        Snapshot(np.array(sample, dtype=float), np.zeros(population), step)
        for sample, step in zip(positions, steps, strict=True)
    )
    return RunRecording(config, interval, samples, False)


def _compare(recording: RunRecording) -> Comparison:
    """Compare the first two fish as singletons.

    :param recording: Synthetic recording with at least two fish.
    :return: Comparison for the full sample coverage.
    """
    return compare_cohorts(recording, recording.samples, (0,), (1,), 0)


def test_exact_weight_with_rotating_relative_vector() -> None:
    """Distinguish the exact weighting from an ordinary unit projection."""
    recording = _recording([[(0, 0), (3, 0)], [(0, 0), (0, 4)]])
    result = _compare(recording)
    row = result.intervals[0]
    assert (row.weight_x, row.weight_y, row.weight_magnitude) == pytest.approx(
        (3 / 7, 4 / 7, 5 / 7)
    )
    assert (row.a_rate_bl_per_s, row.b_rate_bl_per_s, row.separation_rate_bl_per_s) == (
        0,
        1,
        1,
    )
    assert row.separation_trend == "divergence"
    assert row.a_angle_deg is None
    assert row.a_angle_issue == "centroid effectively stationary"


def test_irregular_timing_signed_shares_and_period_coverage() -> None:
    """Use real elapsed time, reconcile signed shares and expose partial coverage."""
    recording = _recording(
        [[(0, 0), (4, 0)], [(3, 0), (5, 0)], [(3, 0), (7, 0)]],
        steps=[0, 1, 3],
        interval=2,
    )
    result = _compare(recording)
    first, second = result.intervals
    assert (first.a_rate_bl_per_s, first.b_rate_bl_per_s) == (-3, 1)
    assert (second.midpoint_s, second.duration_s, second.b_rate_bl_per_s) == (2, 2, 1)
    assert (first.separation_trend, second.separation_trend) == (
        "convergence",
        "divergence",
    )
    assert first.a_angle_deg == 0 and first.b_angle_deg == 180
    selected = summarise_period(result.samples[:2], result.intervals[:1])
    assert (selected.a_percent, selected.b_percent) == (150, -50)
    whole = summarise_period(result.samples, result.intervals)
    assert (whole.a_total_bl, whole.b_total_bl, whole.observed_change_bl) == (-3, 3, 0)
    assert whole.attributed_duration_s == 3
    assert whole.a_percent is None and whole.b_percent is None
    cumulative = cumulative_contributions(result.samples, result.intervals)
    assert [row.b_total_bl for row in cumulative] == [0, 1, 3]
    assert [row.observed_change_bl for row in cumulative] == [0, -2, 0]
    tied = distance_extreme(
        [(row.time_s, row.separation_bl) for row in result.samples], maximum=True
    )
    assert tied.times_s == [0, 3]


@pytest.mark.parametrize(
    ("start", "end", "weight", "contributions"),
    [
        ([(0, 0), (0, 0)], [(1, 1), (1, 1)], None, (None, None)),
        ([(0, 0), (0, 0)], [(0, 0), (4, 0)], 1, (0, 4)),
        ([(0, 0), (4, 0)], [(4, 0), (0, 0)], 0, (0, 0)),
    ],
)
def test_degenerate_reference_vectors(
    start: list[tuple[int, int]],
    end: list[tuple[int, int]],
    weight: float | None,
    contributions: tuple[float | None, float | None],
) -> None:
    """Distinguish coincident endpoints, zero weights and valid zero contributions.

    :param start: Initial positions of cohorts A and B in BL.
    :param end: Final positions of cohorts A and B in BL.
    :param weight: Expected horizontal weight.
    :param contributions: Expected signed contribution rates in BL/s.
    """
    result = _compare(_recording([start, end]))
    row = result.intervals[0]
    assert row.weight_x == weight
    assert (row.a_rate_bl_per_s, row.b_rate_bl_per_s) == contributions
    if weight is None or weight == 0:
        assert row.a_angle_deg is None and row.b_angle_deg is None
        assert row.separation_rate_bl_per_s == 0


def test_periodic_crossing_and_swap() -> None:
    """Link both boundary-crossing traces in a consistent shared periodic image."""
    recording = _recording(
        [[(98, 20), (2, 20)], [(0, 20), (4, 20)]], boundary=Boundary.PERIODIC
    )
    result = _compare(recording)
    assert [(row.a_x_bl, row.b_x_bl) for row in result.samples] == [
        (98, 102),
        (100, 104),
    ]
    assert [row.separation_bl for row in result.samples] == [4, 4]
    assert all(
        row.a_to_b_bound_bl == row.b_to_a_bound_bl == 4 for row in result.samples
    )
    first = result.intervals[0]
    assert (first.a_rate_bl_per_s, first.b_rate_bl_per_s) == (-2, 2)
    assert (first.a_angle_deg, first.b_angle_deg) == (0, 180)

    swapped = compare_cohorts(recording, recording.samples, (1,), (0,), 1)
    other = swapped.intervals[0]
    assert other.weight_x == -first.weight_x
    assert other.separation_rate_bl_per_s == first.separation_rate_bl_per_s == 0
    assert other.a_rate_bl_per_s == first.b_rate_bl_per_s
    assert other.a_angle_deg == first.b_angle_deg
    assert recording.samples[0].positions[1, 0] == 2


def test_periodic_ambiguity_and_missing_intervals() -> None:
    """Withhold ambiguous geometry and avoid bridging across invalid samples."""
    recording = _recording(
        [
            [(0, 10), (48, 10)],
            [(0, 10), (50, 10)],
            [(0, 10), (52, 10)],
            [(0, 10), (53, 10)],
            [(0, 10), (55, 10)],
        ],
        steps=[0, 1, 2, 3, 5],
        boundary=Boundary.PERIODIC,
    )
    result = _compare(recording)
    assert [row.trajectory_segment for row in result.samples] == [1, None, 2, 2, 3]
    assert result.samples[1].separation_bl is None
    assert result.samples[1].b_to_a_status == "unavailable"
    assert [row.b_change_bl for row in result.intervals] == [None, None, -1, None]
    assert result.intervals[-1].issue == "gap in recorded samples"
    coverage = summarise_period(result.samples, result.intervals)
    assert coverage.a_total_bl is None and coverage.b_percent is None
    assert coverage.b_subtotal_bl == -1 and coverage.attributed_interval_count == 1
    assert coverage.observed_change_bl == -3
    assert coverage.b_to_a.status == "incomplete coverage"

    switched = _compare(
        _recording(
            [[(0, 10), (49, 10)], [(0, 10), (51, 10)]],
            boundary=Boundary.PERIODIC,
        )
    )
    assert [row.separation_bl for row in switched.samples] == [49, 49]
    assert switched.intervals[0].issue == (
        "individual periodic displacements require different image shifts"
    )
    assert switched.intervals[0].separation_rate_bl_per_s is None

    alternate = _compare(
        _recording(
            [[(0, 10), (4, 10)], [(50, 10), (54, 10)]],
            boundary=Boundary.PERIODIC,
            speed=50,
        )
    )
    assert alternate.intervals[0].issue == (
        "multiple periodic displacements fit the configured travel bound"
    )


def test_bound_uses_maximum_source_extent_and_strict_threshold() -> None:
    """Use an enclosing extent for arbitrary cohorts and preserve directionality."""
    recording = _recording([[(0, 0), (8, 0), (8, 0), (14, 0)]], attraction_radius=14)
    result = compare_cohorts(recording, recording.samples, (0,), (1, 2, 3), 1)
    row = result.samples[0]
    assert row.separation_bl == 10
    assert row.b_max_radius_bl == 4
    assert row.b_gyration_bl == pytest.approx(np.sqrt(8))
    assert row.b_to_a_bound_bl == 14
    assert row.b_to_a_status == "inconclusive"
    assert row.a_to_b_status == "guaranteed"
    assert row.a_to_b_bound_bl == pytest.approx(np.sqrt(108))
    summary = summarise_period(result.samples, result.intervals)
    assert summary.attribution_status == "no intervals"
    assert summary.a_total_bl is None and summary.observed_change_bl == 0


def test_periodic_local_and_enclosed_translation_invariance() -> None:
    """Agree after a constant translation between locally equivalent arenas."""
    positions = np.array(
        [[(14, 20), (17, 20), (19, 20)], [(14, 21), (17, 21), (19, 21)]]
    )
    enclosed = _recording(positions)
    periodic = _recording(positions + (20, 15), boundary=Boundary.PERIODIC)
    results = [
        compare_cohorts(recording, recording.samples, (0,), (1, 2), 1)
        for recording in (enclosed, periodic)
    ]
    assert results[0].intervals == results[1].intervals
    assert (
        results[0].intervals[0].a_angle_deg == results[0].intervals[0].b_angle_deg == 90
    )
    for result in results:
        row = result.samples[0]
        assert (row.b_to_a_bound_bl, row.b_max_radius_bl, row.b_gyration_bl) == (
            5,
            1,
            1,
        )


def test_invalid_membership() -> None:
    """Reject empty, overlapping and out-of-range selections."""
    recording = _recording([[(0, 0), (4, 0)]])
    for a, b, message in (
        ((0,), (0,), "Shared fish IDs"),
        ((), (1,), "unique fish IDs"),
        ((0,), (2,), "within the recording"),
    ):
        with pytest.raises(ValueError, match=message):
            compare_cohorts(recording, recording.samples, a, b, 1)


def _read_rows(path: Path) -> list[dict[str, str]]:
    """Read the machine-readable data from one cohort export.

    :param path: CSV path generated by the comparison CLI.
    :return: Rows indexed by their exported header names.
    """
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def test_baseline_comparison_cli(tmp_path: Path) -> None:
    """Reproduce the published seed-42 comparison from the original sources.

    :param tmp_path: Temporary directory for both comparison exports.
    """
    output = tmp_path / "comparison.csv"
    common = [
        "--analyse",
        "--compare-cohorts",
        "--run-recording",
        str(_BASELINE / "recording.json"),
        "--analysis-spreadsheet",
        str(_BASELINE / "analysis.xlsx"),
        "--analysis-preset",
        str(_BASELINE / "analysis.json"),
    ]
    full_window = ["--start", "6.5", "--end", "10.5"]
    assert (
        main(
            [
                *common,
                *full_window,
                "--group",
                "G3",
                "--snapshot",
                "7",
                "--group-b",
                "G37",
                "--snapshot-b",
                "7",
                "--label-a",
                "G3",
                "--label-b",
                "G37",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    metadata = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
    assert metadata["recording"]["seed"] == 42
    assert metadata["coordinates"]["spatially_unwrapped_samples"] == 0
    assert metadata["model_parameters"]["group_distance_bl"] == 5
    for suffix, published in (("a", "g3"), ("b", "g37")):
        cohort_dir = _BASELINE / f"{published}-cohort"
        ids = (cohort_dir / f"{published}.fish.txt").read_text().split()
        assert metadata[f"cohort_{suffix}"]["fish_ids"] == list(map(int, ids))
        actual_rows = _read_rows(output.with_suffix(f".{suffix}.csv"))
        expected_rows = _read_rows(cohort_dir / f"{published}.csv")
        measured_fields = {
            "polarisation",
            "rotational_order",
            "mean_nearest_neighbour_distance",
            "radius_of_gyration",
            "mean_speed",
            "centroid_x_bl",
            "centroid_y_bl",
            "pair_separation_bl",
            "pair_heading_difference_deg",
        }

        # Floating-point reductions can differ in their final digits across platforms.
        for actual, expected in zip(actual_rows, expected_rows, strict=True):
            assert actual.keys() == expected.keys()
            for field, value in expected.items():
                if field in measured_fields and value:
                    assert actual[field], field
                    assert float(actual[field]) == pytest.approx(
                        float(value), rel=0, abs=1e-12
                    ), field
                else:
                    assert actual[field] == value, field

    samples = _read_rows(output)
    intervals = _read_rows(output.with_suffix(".intervals.csv"))
    assert [float(row["time_s"]) for row in samples] == [
        6.5 + index / 2 for index in range(9)
    ]
    assert [float(row["midpoint_s"]) for row in intervals] == [
        6.75 + index / 2 for index in range(8)
    ]
    assert float(samples[6]["separation_bl"]) == pytest.approx(7.92, abs=0.005)
    assert metadata["separation"]["maximum"]["value_bl"] == pytest.approx(
        12.41, abs=0.005
    )
    assert metadata["separation"]["maximum"]["times_s"] == [8]
    published_rates = [
        (1.33, 2.08, 3.41),
        (1.20, 0.89, 2.09),
        (0.61, -0.54, 0.08),
        (-0.05, -1.89, -1.93),
        (-0.49, -2.80, -3.28),
        (-0.77, -3.00, -3.77),
        (-0.70, -3.00, -3.69),
        (-0.56, -2.99, -3.56),
    ]
    for row, expected in zip(intervals, published_rates, strict=True):
        rates = tuple(
            float(row[key])
            for key in (
                "a_rate_bl_per_s",
                "b_rate_bl_per_s",
                "separation_rate_bl_per_s",
            )
        )
        assert rates == pytest.approx(expected, abs=0.005)
        assert rates[0] + rates[1] == pytest.approx(rates[2], abs=1e-12)

    assert float(intervals[0]["b_angle_deg"]) == pytest.approx(135, abs=0.2)
    assert float(intervals[5]["b_angle_deg"]) < 1
    assert all(float(row["b_angle_deg"]) < 2 for row in intervals[6:])
    assert "periods" not in metadata
    bound = metadata["whole_window"]["b_to_a"]
    assert bound["maximum_bound"]["value_bl"] == pytest.approx(13.78, abs=0.005)
    assert bound["maximum_bound"]["times_s"] == [8]
    assert bound["guaranteed_samples"] == 9
    assert len(list(tmp_path.glob("*.svg"))) == 6
    for filename in metadata["outputs"]["charts"].values():
        assert ElementTree.parse(tmp_path / filename).getroot().tag == f"{_SVG}svg"

    trajectory = ElementTree.parse(output.with_suffix(".trajectory.svg"))
    assert len(trajectory.findall(f".//{_SVG}path[@class='connector']")) == 3
    replay = tmp_path / "replay.csv"
    assert (
        main(
            [
                *common,
                *full_window,
                "--group",
                "G3",
                "--snapshot",
                "8",
                "--fish-file-b",
                str(output.with_suffix(".b.fish.txt")),
                "--output",
                str(replay),
                "--cohort-chart-format",
                "none",
            ]
        )
        == 0
    )
    assert replay.read_bytes() == output.read_bytes()
    assert not list(tmp_path.glob("replay.*.svg"))

    convergence = tmp_path / "convergence.csv"
    assert (
        main(
            [
                *common,
                "--start",
                "8",
                "--end",
                "9.5",
                "--fish-file",
                str(output.with_suffix(".a.fish.txt")),
                "--fish-file-b",
                str(output.with_suffix(".b.fish.txt")),
                "--output",
                str(convergence),
                "--cohort-chart-format",
                "none",
            ]
        )
        == 0
    )
    metadata = json.loads(convergence.with_suffix(".json").read_text(encoding="utf-8"))
    assert metadata["whole_window"]["b_percent"] == pytest.approx(85.47, abs=0.005)


def test_independent_group_snapshots_and_output_collision(tmp_path: Path) -> None:
    """Resolve cohorts independently, even outside a single-sample window.

    :param tmp_path: Destination for the numerical outputs and reusable ID file.
    """
    common = [
        "--analyse",
        "--compare-cohorts",
        "--run-recording",
        str(_BASELINE / "recording.json"),
        "--analysis-spreadsheet",
        str(_BASELINE / "analysis.xlsx"),
        "--start",
        "6.5",
        "--end",
        "6.5",
        "--cohort-chart-format",
        "none",
    ]
    output = tmp_path / "single.csv"
    assert (
        main(
            [
                *common,
                "--group",
                "G3",
                "--snapshot",
                "8",
                "--group-b",
                "G37",
                "--snapshot-b",
                "9",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    metadata = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
    assert metadata["cohort_a"]["selection"]["recorded_at_s"] == 8
    assert metadata["cohort_b"]["selection"]["recorded_at_s"] == 9
    assert metadata["cohort_b"]["fish_ids"] == [26, 92]
    assert len(_read_rows(output)) == 1
    assert not _read_rows(output.with_suffix(".intervals.csv"))
    assert metadata["whole_window"]["attribution_status"] == "no intervals"

    fish_file = output.with_suffix(".b.fish.txt")
    expected_ids = fish_file.read_bytes()
    with pytest.raises(SystemExit, match="2"):
        main(
            [
                *common,
                "--fish-ids",
                "1",
                "--fish-file-b",
                str(fish_file),
                "--output",
                str(output),
            ]
        )

    assert fish_file.read_bytes() == expected_ids
