"""Verify rotational order detection against controlled sampled evidence."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from shoalsim.analysis.rotational_events import (
    GroupRotation,
    IntervalEnd,
    RotationalEventType,
    RotationalSettings,
    RotationSample,
    detect_rotational_order,
)
from shoalsim.analysis.structural_events import (
    EventGroup,
    StructuralEvent,
    StructuralEventType,
)
from shoalsim.persistence.analysis_preset import AnalysisPreset


def _samples(
    rows: list[tuple[float, dict[int, float | None]]],
) -> tuple[RotationSample, ...]:
    """Create chronological samples from explicit group readings.

    :param rows: Times in seconds and the readings of extant groups.
    :return: Indexed observations for detection.
    """
    return tuple(
        RotationSample(
            step, time, tuple(GroupRotation(*entry) for entry in groups.items())
        )
        for step, (time, groups) in enumerate(rows)
    )


def test_hysteresis_persistence_and_recovery() -> None:
    """Keep the measured onset and confirmation bounds through interruptions."""
    readings = [
        (0.0, 0.65),
        (0.2, 0.70),
        (0.6, 0.69),
        (1.0, 0.70),
        (1.9, 0.80),
        (3.1, 0.75),
        (3.2, 0.55),
        (3.3, 0.49),
        (4.0, 0.50),
        (5.0, 0.49),
        (6.2, 0.45),
        (7.1, 0.40),
        (8.0, 0.80),
        (10.2, 0.81),
        (12.0, 0.48),
    ]
    samples = _samples([(time, {0: value, 1: 0.69}) for time, value in readings])
    result = detect_rotational_order(samples, (), RotationalSettings())
    assert result == detect_rotational_order(samples, (), RotationalSettings())
    assert [(e.kind, e.timestamp, e.confirmation_time) for e in result.events] == [
        (RotationalEventType.ESTABLISHED, 1.0, 3.1),
        (RotationalEventType.LOST, 5.0, 7.1),
        (RotationalEventType.ESTABLISHED, 8.0, 10.2),
    ]
    assert result.events[0].onset_value == 0.70
    assert result.events[0].confirmation_value == 0.75
    assert all(event.group_id == 0 for event in result.events)
    first, last = result.intervals
    assert (first.start, first.end, first.duration) == (1.0, 5.0, 4.0)
    assert first.loss is result.events[1]
    assert last.end == 12.0
    assert last.end_reason is IntervalEnd.RECORDING_END
    assert last.truncated


def test_missing_data_breaks_pending_transitions() -> None:
    """Confirm on consecutive valid readings and retain missing-data spans."""
    samples = _samples(
        [
            (0, {0: 0.8, 1: 0.9}),
            (1, {0: None, 1: 0.9}),
            (2, {0: 0.8, 1: 0.9}),
            (3, {0: 0.8, 1: 0.4}),
            (4, {0: 0.8, 1: float("nan")}),
            (5, {0: 0.7, 1: 0.4}),
            (6, {0: 0.6, 1: 0.4}),
        ]
    )
    result = detect_rotational_order(samples, (), RotationalSettings())
    assert [(e.group_id, e.timestamp, e.confirmation_time) for e in result.events] == [
        (1, 0, 2),
        (0, 2, 4),
    ]
    assert [(g.group_id, g.start, g.end) for g in result.gaps] == [
        (0, 1, 2),
        (1, 4, 5),
    ]
    assert result.intervals[0].starts_at_recording_boundary


@pytest.mark.parametrize(
    "kind", [StructuralEventType.MERGER, StructuralEventType.SPLIT]
)
def test_reorganisation_cancels_prior_order(kind: StructuralEventType) -> None:
    """Reassess a surviving identity after a merger or split.

    :param kind: Structural reorganisation affecting the identity.
    """
    samples = _samples(
        [
            (0, {3: 0.8, 4: 0.8}),
            (1, {3: 0.8, 4: 0.8}),
            (2, {3: 0.8, 4: 0.8}),
            (3, {3: 0.8}),
            (4, {3: 0.8}),
            (5, {3: 0.8}),
            (6, {}),
        ]
    )
    group = EventGroup(3, 4)
    event = StructuralEvent(0, kind, 3, 3.0, 2, (group,), (group,), (), ())
    result = detect_rotational_order(samples, (event,), RotationalSettings())
    assert [(e.group_id, e.timestamp, e.confirmation_time) for e in result.events] == [
        (3, 0, 2),
        (4, 0, 2),
        (3, 3, 5),
    ]
    assert [(i.group_id, i.end, i.end_reason) for i in result.intervals] == [
        (3, 3, IntervalEnd.REORGANISATION),
        (4, 3, IntervalEnd.DISSOLUTION),
        (3, 6, IntervalEnd.DISSOLUTION),
    ]
    assert all(event.ordered for event in result.events)


def test_immediate_transitions_at_equal_thresholds() -> None:
    """Apply the inclusive establishment and strict loss inequalities."""
    settings = RotationalSettings(0.5, 0.5, 0, 0)
    samples = _samples([(0, {}), (1, {0: 0.4}), (2, {0: 0.5}), (3, {0: 0.49})])
    result = detect_rotational_order(samples, (), settings)
    assert [(e.timestamp, e.confirmation_time) for e in result.events] == [
        (2, 2),
        (3, 3),
    ]
    assert result.intervals[0].end_reason is IntervalEnd.LOSS


@pytest.mark.parametrize(
    "changes",
    [
        {"establishment_threshold": 1.01},
        {"loss_threshold": -0.01},
        {"loss_threshold": 0.8},
        {"establishment_persistence": -1},
        {"loss_persistence": float("inf")},
        {"loss_persistence": float("nan")},
    ],
)
def test_invalid_settings(changes: dict[str, float]) -> None:
    """Reject inconsistent thresholds and invalid persistence.

    :param changes: Parameter overrides that violate the detection constraints.
    """
    with pytest.raises(ValueError):
        replace(RotationalSettings(), **changes)


def test_preset_round_trip_and_legacy_defaults(tmp_path: Path) -> None:
    """Round-trip custom criteria and open older presets with default criteria.

    :param tmp_path: Temporary preset destination.
    """
    path = tmp_path / "analysis.json"
    preset = AnalysisPreset(rotational_order=RotationalSettings(0.8, 0.3, 0.6, 1.2))
    preset.save(path)
    assert AnalysisPreset.load(path) == preset
    payload = json.loads(preset.to_json())
    del payload["settings"]["rotational_order"]
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert AnalysisPreset.load(path).rotational_order == RotationalSettings()


def test_membership_changes_preserve_candidates_and_new_groups_start_fresh() -> None:
    """Continue through routine transfers and discard candidates on retirement."""
    samples = _samples(
        [
            (0, {0: 0.75, 1: 0.75}),
            (1, {0: 0.8, 2: 0.9}),
            (2.2, {0: 0.8, 2: 0.9}),
            (3.1, {0: 0.8, 2: 0.9}),
        ]
    )
    transfer = StructuralEvent(
        0,
        StructuralEventType.TRANSFER,
        1,
        1.0,
        0,
        (EventGroup(1, 2),),
        (EventGroup(0, 3),),
        (1,),
        (),
    )
    result = detect_rotational_order(samples, (transfer,), RotationalSettings())
    assert [(e.group_id, e.timestamp, e.confirmation_time) for e in result.events] == [
        (0, 0.0, 2.2),
        (2, 1.0, 3.1),
    ]


def test_short_persistence_confirms_at_next_sample() -> None:
    """Measure persistence in simulated time even across irregular sample gaps."""
    samples = _samples([(0, {0: 0.9}), (0.5, {0: 0.8}), (1.3, {0: 0.3})])
    result = detect_rotational_order(
        samples, (), RotationalSettings(establishment_persistence=0.1)
    )
    (event,) = result.events
    assert (event.timestamp, event.confirmation_time) == (0, 0.5)
    assert result.intervals[0].end_reason is IntervalEnd.RECORDING_END
