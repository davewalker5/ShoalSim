"""Check group motion across recorded intervals and boundary conditions."""

from dataclasses import replace

import numpy as np
import pytest

from shoalsim.analysis.group_dynamics import GroupObservation, measure_dynamics
from shoalsim.analysis.group_identity import GroupIdentityTracker
from shoalsim.analysis.group_measurement import measure_groups
from shoalsim.model.configuration import DEFAULTS, Boundary
from shoalsim.model.spatial import SpatialGroupSettings, identify_groups
from shoalsim.model.state import Snapshot


@pytest.mark.parametrize(
    ("previous_x", "current_x", "target_x", "closing"),
    [
        (99.0, 1.0, 12.0, 2.0),
        (1.0, 3.0, 90.0, -2.0),
    ],
)
def test_periodic_translation_and_inter_group_relationships(
    previous_x: float, current_x: float, target_x: float, closing: float
) -> None:
    """Measure approach and retreat in the minimum-image direction.

    :param previous_x: Previous X of the moving group's first member, in BL.
    :param current_x: Current X of the moving group's first member, in BL.
    :param target_x: X coordinate of the stationary group's first member, in BL.
    :param closing: Expected radial closing speed in BL/s.
    """
    config = replace(DEFAULTS, width=100, population=4, time_step=0.1)
    tracker = GroupIdentityTracker()
    settings = SpatialGroupSettings(1.0)
    observations = []
    for step, x in ((0, previous_x), (10, current_x)):
        sample = Snapshot(
            np.array(
                [[x, 10], [(x + 0.5) % 100, 10], [target_x, 10], [target_x + 0.5, 10]]
            ),
            np.zeros(4),
            step,
            speeds=np.full(4, 4.0),
        )
        groups = identify_groups(sample, config, settings)
        observations.append(
            GroupObservation(
                sample, replace(groups, persistent_ids=tracker.observe(groups).ids)
            )
        )

    previous, current = observations
    measured = measure_groups(current.sample, config, current.groups)
    dynamics = measure_dynamics(measured, current, config, previous)
    moving, stationary = dynamics.groups.values()
    assert moving.motion.velocity_x == pytest.approx(2.0)
    assert moving.motion.velocity_y == pytest.approx(0.0)
    assert moving.motion.speed == pytest.approx(2.0)
    assert moving.motion.relative_speed == pytest.approx(50.0)
    assert moving.motion.heading == pytest.approx(90.0)
    assert stationary.motion.speed == pytest.approx(0.0)
    assert stationary.motion.heading is None
    relationship = moving.nearest
    assert relationship is not None and relationship.target_id == 1
    assert relationship.separation == pytest.approx(11.0 if closing > 0 else 13.0)
    assert relationship.minimum_distance == pytest.approx(relationship.separation - 0.5)
    assert relationship.bearing == pytest.approx(90.0 if closing > 0 else 270.0)
    assert relationship.heading_offset == pytest.approx(0.0 if closing > 0 else 180.0)
    assert relationship.closing_speed == pytest.approx(closing)
    assert dynamics.relationships[1][0].closing_speed == pytest.approx(closing)
    assert moving.in_direction_id == (1 if closing > 0 else None)
    assert moving.approaching_id == (1 if closing > 0 else None)
    assert stationary.in_direction_id is None
    assert stationary.approaching_id == (0 if closing > 0 else None)


def test_stationary_membership_change() -> None:
    """Exclude a joining fish's effect on the geometric centre from translation."""
    config = replace(DEFAULTS, population=3, boundary=Boundary.ENCLOSED)
    tracker = GroupIdentityTracker()
    observations = []
    for step, newcomer in ((0, 30.0), (10, 7.0)):
        sample = Snapshot(np.array([[5, 5], [6, 5], [newcomer, 5]]), np.zeros(3), step)
        groups = identify_groups(sample, config, SpatialGroupSettings(1.0))
        observations.append(
            GroupObservation(
                sample, replace(groups, persistent_ids=tracker.observe(groups).ids)
            )
        )

    previous, current = observations
    measured = measure_groups(current.sample, config, current.groups)
    first = measure_dynamics(measured, current, config)
    assert first.groups[0].motion.speed is None
    later = measure_dynamics(measured, current, config, previous)
    assert later.groups[0].motion.speed == pytest.approx(0.0)
    assert later.groups[0].motion.heading is None
    assert later.groups[0].nearest is None
