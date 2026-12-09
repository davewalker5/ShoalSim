"""Measure collective translation and relationships at recorded sample times."""

from dataclasses import astuple, dataclass
from itertools import combinations
from math import atan2, degrees, hypot

import numpy as np

from shoalsim.analysis.group_measurement import GroupAnalysis
from shoalsim.model.configuration import Boundary, Configuration
from shoalsim.model.spatial import SpatialGroups, group_label, pair_distances
from shoalsim.model.state import FloatArray, Snapshot

MINIMUM_HEADING_SPEED = 0.01  # BL/s
TRAVEL_DIRECTION_TOLERANCE = 30.0  # degrees
_POSITION_TOLERANCE = 1e-12  # BL

MOTION_HEADERS = (
    "Centre velocity X (BL/s)",
    "Centre velocity Y (BL/s)",
    "Centre speed (BL/s)",
    "Relative speed (%)",
    "Heading (deg)",
)
RELATIONSHIP_HEADERS = (
    "Centre separation (BL)",
    "Minimum inter-group distance (BL)",
    "Relative bearing (deg)",
    "Heading offset (deg)",
    "Closing speed (BL/s)",
)
NEIGHBOUR_HEADERS = (
    "Nearest group",
    *RELATIONSHIP_HEADERS,
    "Group in direction of travel",
    "Group with decreasing separation",
)


@dataclass(frozen=True)
class GroupObservation:
    """Recorded positions and their connectivity, both from the same sample."""

    sample: Snapshot
    groups: SpatialGroups


@dataclass(frozen=True)
class GroupMotion:
    """Mean retained-member velocity in BL/s, relative speed and compass heading."""

    velocity_x: float | None = None
    velocity_y: float | None = None
    speed: float | None = None
    relative_speed: float | None = None
    heading: float | None = None


@dataclass(frozen=True)
class GroupRelationship:
    """Proximity and motion of a target group relative to a source group."""

    target_id: int
    separation: float | None
    minimum_distance: float
    bearing: float | None
    heading_offset: float | None
    closing_speed: float | None


@dataclass(frozen=True)
class GroupDynamics:
    """Motion and nearest-neighbour summaries for a single group."""

    motion: GroupMotion
    nearest: GroupRelationship | None
    in_direction_id: int | None
    approaching_id: int | None


@dataclass(frozen=True)
class DynamicsObservation:
    """Group dynamics keyed by component, and directed relationships by source ID."""

    groups: dict[int, GroupDynamics]
    relationships: dict[int, list[GroupRelationship]]


def relationship_cells(
    relationship: GroupRelationship | None,
) -> tuple[str | float | None, ...]:
    """Prepare a directed relationship for a table or workbook.

    :param relationship: Readings for the target group, if available.
    :return: Target label, separation, proximity and directional measurements.
    """
    if relationship is None:
        return (None,) * (1 + len(RELATIONSHIP_HEADERS))

    return (
        group_label(relationship.target_id),
        relationship.separation,
        relationship.minimum_distance,
        relationship.bearing,
        relationship.heading_offset,
        relationship.closing_speed,
    )


def dynamics_cells(dynamics: GroupDynamics | None) -> tuple[str | float | None, ...]:
    """Prepare motion and neighbour summaries in heading order.

    :param dynamics: Group dynamics for the selected sample, if available.
    :return: Translation, nearest-neighbour readings and direction-of-travel label.
    """
    if dynamics is None:
        return (None,) * (len(MOTION_HEADERS) + len(NEIGHBOUR_HEADERS))

    target = dynamics.in_direction_id
    approaching = dynamics.approaching_id
    return (
        *astuple(dynamics.motion),
        *relationship_cells(dynamics.nearest),
        group_label(target) if target is not None else None,
        group_label(approaching) if approaching is not None else None,
    )


def _heading(x: float, y: float) -> float:
    """Convert a non-zero Cartesian vector to a clockwise compass angle.

    :param x: Eastward component.
    :param y: Northward component.
    :return: Angle in degrees in the half-open interval [0, 360).
    """
    angle = degrees(atan2(x, y)) % 360.0
    return 0.0 if angle == 360.0 else angle


def _minimum_image(offsets: FloatArray, periodic_size: FloatArray | None) -> FloatArray:
    """Choose shortest Cartesian displacements on the recorded arena.

    :param offsets: Displacement vectors in BL.
    :param periodic_size: Periodic axis lengths in BL, or None for enclosed walls.
    :return: Minimum-image vectors in BL.
    """
    if periodic_size is None:
        return offsets

    return offsets - periodic_size * np.rint(offsets / periodic_size)


def _direction_is_ambiguous(
    offsets: FloatArray, periodic_size: FloatArray | None
) -> bool:
    """Check whether opposite directions are equally short on a periodic axis.

    :param offsets: Minimum-image offsets in BL.
    :param periodic_size: Periodic axis lengths in BL, or None for enclosed walls.
    :return: Whether any displacement has an ambiguous direction.
    """
    return periodic_size is not None and bool(
        np.any(
            np.isclose(
                np.abs(offsets), periodic_size / 2, rtol=0, atol=_POSITION_TOLERANCE
            )
        )
    )


def _motion(
    group_id: int,
    members: tuple[int, ...],
    mean_speed: float | None,
    current: GroupObservation,
    previous: GroupObservation | None,
    config: Configuration,
    periodic_size: FloatArray | None,
) -> GroupMotion:
    """Estimate collective translation from fish present under the same ID.

    :param group_id: Current persistent group identifier.
    :param members: Indices of current member fish in recording order.
    :param mean_speed: Current group members' mean swimming speed in BL/s.
    :param current: Current recorded observation.
    :param previous: Previous recorded observation, if available.
    :param config: Configuration supplying seconds per simulation step.
    :param periodic_size: Periodic axis lengths in BL, or None for enclosed walls.
    :return: Translation over the preceding sample interval, when supported.
    """
    if previous is None or not current.groups.persistent_ids:
        return GroupMotion()

    previous_groups = previous.groups
    retained = [
        fish
        for fish in members
        if previous_groups.persistent_ids[previous_groups.membership[fish]] == group_id
    ]
    if len(retained) < 2:
        return GroupMotion()

    # Compare the same fish at both endpoints so membership changes cannot
    # shift the measured centre. Wrap each fish's displacement before averaging.
    offsets = _minimum_image(
        current.sample.positions[retained] - previous.sample.positions[retained],
        periodic_size,
    )
    if _direction_is_ambiguous(offsets, periodic_size):
        return GroupMotion()

    elapsed = (current.sample.step - previous.sample.step) * config.time_step
    x, y = map(float, offsets.mean(axis=0) / elapsed)
    speed = hypot(x, y)
    return GroupMotion(
        x,
        y,
        speed,
        100.0 * speed / mean_speed if mean_speed else None,
        _heading(x, y) if speed >= MINIMUM_HEADING_SPEED else None,
    )


def _relationship(
    target: int,
    offset: FloatArray | None,
    minimum: float,
    source_motion: GroupMotion,
    target_motion: GroupMotion,
    periodic_size: FloatArray | None,
) -> GroupRelationship:
    """Measure proximity, bearing and radial approach for a directed pair.

    :param target: Persistent or sample-local identifier of the other group.
    :param offset: Minimum-image displacement between current centres in BL.
    :param minimum: Closest distance between any two members in BL.
    :param source_motion: Estimated translation of the reference group.
    :param target_motion: Estimated translation of the other group.
    :param periodic_size: Periodic axis lengths in BL, or None for enclosed walls.
    :return: Current separation and directional readings where defined.
    """
    if offset is None:
        return GroupRelationship(target, None, minimum, None, None, None)

    x, y = map(float, offset)
    separation = hypot(x, y)
    if separation <= _POSITION_TOLERANCE or _direction_is_ambiguous(
        offset, periodic_size
    ):
        return GroupRelationship(target, separation, minimum, None, None, None)

    bearing = _heading(x, y)
    heading_offset = None
    if source_motion.heading is not None:
        heading_offset = abs((bearing - source_motion.heading + 180) % 360 - 180)

    # Project relative translation onto the line between the current centres.
    # A positive projection reduces separation. Membership changes do not
    # contribute to either group's translation estimate.
    vx, vy = source_motion.velocity_x, source_motion.velocity_y
    other_x, other_y = target_motion.velocity_x, target_motion.velocity_y
    closing_speed = None
    if (
        vx is not None
        and vy is not None
        and other_x is not None
        and other_y is not None
    ):
        closing_speed = ((vx - other_x) * x + (vy - other_y) * y) / separation

    return GroupRelationship(
        target, separation, minimum, bearing, heading_offset, closing_speed
    )


def measure_dynamics(
    measured: GroupAnalysis,
    current: GroupObservation,
    config: Configuration,
    previous: GroupObservation | None = None,
) -> DynamicsObservation:
    """Measure translation and relationships without depending on replay order.

    :param measured: Group measurements for the current observation.
    :param current: Current snapshot and connectivity with persistent IDs if known.
    :param config: Recording configuration and boundary conditions.
    :param previous: Immediately preceding observation, with persistent IDs.
    :return: Per-group summaries and directed pair relationships at this sample.
    :raises ValueError: The provided observations do not describe successive steps
        with consistent settings and fish counts.
    """
    if measured.step != current.sample.step or current.groups.step != measured.step:
        raise ValueError("Group measurements and connectivity must match the sample.")

    if previous is not None and (
        previous.groups.step != previous.sample.step
        or previous.sample.step >= current.sample.step
        or previous.groups.settings != current.groups.settings
        or previous.sample.positions.shape != current.sample.positions.shape
        or not previous.groups.persistent_ids
    ):
        raise ValueError("Previous group observation must have compatible identities.")

    periodic_size = (
        np.array([config.width, config.height], dtype=float)
        if config.boundary is Boundary.PERIODIC
        else None
    )
    members = {
        group.display_id: current.groups.components[group.component_id]
        for group in measured.groups
    }
    motions = {
        group.display_id: _motion(
            group.display_id,
            members[group.display_id],
            group.behaviour.mean_speed,
            current,
            previous,
            config,
            periodic_size,
        )
        for group in measured.groups
    }
    centres = {}
    for group in measured.groups:
        geometry = group.geometry
        if geometry and geometry.centre_x is not None and geometry.centre_y is not None:
            centres[group.display_id] = np.array([geometry.centre_x, geometry.centre_y])

    relationships: dict[int, list[GroupRelationship]] = {
        group_id: [] for group_id in motions
    }
    if len(members) > 1:
        distances = pair_distances(current.sample.positions, periodic_size)
        for first, second in combinations(members, 2):
            minimum = float(distances[np.ix_(members[first], members[second])].min())
            offset = (
                _minimum_image(centres[second] - centres[first], periodic_size)
                if first in centres and second in centres
                else None
            )
            relationships[first].append(
                _relationship(
                    second,
                    offset,
                    minimum,
                    motions[first],
                    motions[second],
                    periodic_size,
                )
            )
            relationships[second].append(
                _relationship(
                    first,
                    -offset if offset is not None else None,
                    minimum,
                    motions[second],
                    motions[first],
                    periodic_size,
                )
            )

    summaries = {}
    for group in measured.groups:
        neighbours = relationships[group.display_id]
        nearest = min(
            neighbours,
            key=lambda pair: (pair.minimum_distance, pair.target_id),
            default=None,
        )
        in_direction = min(
            (
                (pair.separation, pair.target_id)
                for pair in neighbours
                if pair.separation is not None
                and pair.heading_offset is not None
                and pair.heading_offset <= TRAVEL_DIRECTION_TOLERANCE
            ),
            default=None,
        )
        approaching = min(
            (
                (pair.separation, pair.target_id)
                for pair in neighbours
                if pair.separation is not None
                and pair.closing_speed is not None
                and pair.closing_speed > 0
            ),
            default=None,
        )
        summaries[group.component_id] = GroupDynamics(
            motions[group.display_id],
            nearest,
            in_direction[1] if in_direction is not None else None,
            approaching[1] if approaching is not None else None,
        )

    return DynamicsObservation(summaries, relationships)
