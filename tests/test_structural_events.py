"""Exercise structural event detection with known group and fish histories."""

from dataclasses import replace

import numpy as np
import pytest

from shoalsim.analysis.group_identity import GroupIdentityTracker, MembershipOverlap
from shoalsim.analysis.structural_events import (
    EventGroup,
    EventStatus,
    StructuralEvent,
    StructuralEventDetector,
    StructuralEventType,
)
from shoalsim.model.configuration import DEFAULTS, Boundary
from shoalsim.model.spatial import SpatialGroupSettings, identify_groups
from shoalsim.model.state import Snapshot


def _detect(*positions: tuple[int, ...]) -> tuple[StructuralEvent, ...]:
    """Track real connectivity for stationary clusters at distinct X coordinates.

    :param positions: Fish X coordinates in BL at each successive sample.
    :return: All detected transitions, with later-sample checks where available.
    """
    config = replace(DEFAULTS, boundary=Boundary.ENCLOSED, time_step=0.1)
    settings = SpatialGroupSettings(0.0)
    tracker = GroupIdentityTracker()
    detector = StructuralEventDetector(config.time_step)
    events = []
    for index, sample_x in enumerate(positions):
        sample = Snapshot(
            np.column_stack((sample_x, np.ones(len(sample_x)))),
            np.zeros(len(sample_x)),
            index * 5,
        )
        groups = identify_groups(sample, config, settings)
        events.extend(detector.observe(groups, tracker.observe(groups)))

    return (*events, *detector.finish())


def test_split_and_merger_retain_persistent_lineage() -> None:
    """Retain the parent and successor IDs and record formation and dissolution."""
    combined = (1, 1, 1, 1, 20, 20)
    separated = (1, 1, 10, 10, 20, 20)
    events = _detect(combined, separated, separated, combined, combined)
    initial = [event for event in events if event.step == 0]
    assert [event.kind for event in initial] == [StructuralEventType.FORMATION] * 2
    assert all(event.previous_step is None for event in initial)
    assert [event.event_id for event in events] == list(range(1, len(events) + 1))
    assert [event.step for event in events] == sorted(event.step for event in events)

    (split,) = [event for event in events if event.kind is StructuralEventType.SPLIT]
    assert split.before == (EventGroup(0, 4),)
    assert split.after == (EventGroup(0, 2), EventGroup(2, 2))
    assert split.lineage == (MembershipOverlap(0, 0, 2), MembershipOverlap(0, 2, 2))
    assert split.fish_indices == (0, 1, 2, 3)
    assert split.status is EventStatus.CONFIRMED
    assert split.previous_step == 0 and split.step == 5 and split.check_step == 10
    assert split.timestamp == pytest.approx(0.5)

    (merger,) = [event for event in events if event.kind is StructuralEventType.MERGER]
    assert merger.before == split.after
    assert merger.after == split.before
    assert merger.lineage == (MembershipOverlap(0, 0, 2), MembershipOverlap(2, 0, 2))
    assert merger.status is EventStatus.CONFIRMED
    (dissolved,) = [
        event for event in events if event.kind is StructuralEventType.DISSOLUTION
    ]
    assert dissolved.before == (EventGroup(2, 2),)
    assert dissolved.fish_indices == (2, 3)


def test_temporary_split_is_retained_as_transient() -> None:
    """Keep a brief two-fish breakaway in the raw history."""
    events = _detect((1, 1, 1, 1), (1, 1, 10, 10), (1, 1, 1, 1))
    (split,) = [event for event in events if event.kind is StructuralEventType.SPLIT]
    assert split.status is EventStatus.TRANSIENT
    assert split.check_step == 10
    (merger,) = [event for event in events if event.kind is StructuralEventType.MERGER]
    assert merger.status is EventStatus.UNVERIFIED
    assert merger.check_step is None


def test_individual_changes_and_partial_persistence() -> None:
    """Distinguish arrivals, departures and transfers between surviving groups."""
    events = _detect(
        (1, 1, 1, 1, 1, 20, 20, 20, 40, 50),
        (20, 20, 40, 1, 1, 20, 20, 20, 1, 50),
        (1, 20, 40, 1, 1, 20, 20, 20, 1, 50),
    )
    changes = {event.kind: event for event in events if event.step == 5}
    assert set(changes) == {
        StructuralEventType.TRANSFER,
        StructuralEventType.DEPARTURE,
        StructuralEventType.ARRIVAL,
    }
    transfer = changes[StructuralEventType.TRANSFER]
    assert transfer.fish_indices == (0, 1)
    assert transfer.persistent_fish_indices == (1,)
    assert transfer.status is EventStatus.CONFIRMED
    assert changes[StructuralEventType.DEPARTURE].persistent_fish_indices == (2,)
    assert changes[StructuralEventType.ARRIVAL].persistent_fish_indices == (8,)


def test_dissolution_followed_by_regrouping_is_transient() -> None:
    """Recognise immediate regrouping even though the original ID is retired."""
    events = _detect((1, 1, 1, 1), (1, 2, 3, 4), (1, 1, 1, 1))
    (dissolution,) = [
        event for event in events if event.kind is StructuralEventType.DISSOLUTION
    ]
    assert dissolution.status is EventStatus.TRANSIENT
    assert dissolution.check_step == 10
    final_formation = next(
        event
        for event in events
        if event.step == 10 and event.kind is StructuralEventType.FORMATION
    )
    assert final_formation.after == (EventGroup(1, 4),)
    assert final_formation.status is EventStatus.UNVERIFIED
