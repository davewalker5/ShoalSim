"""Boundary-aware distances and spatial connectivity for simulation snapshots."""

from dataclasses import dataclass
from math import isfinite

import numpy as np

from shoalsim.model.configuration import Boundary, Configuration
from shoalsim.model.state import FloatArray, Snapshot

# Illustrative analysis setting in body lengths.
DEFAULT_GROUP_DISTANCE = 5.0


def group_label(component_id: int) -> str:
    """
    Format a zero-based group identifier for display.

    :param component_id: Zero-based persistent ID or snapshot-local component ID.
    :return: One-based group label.
    """
    return f"G{component_id + 1}"


@dataclass(frozen=True)
class SpatialGroupSettings:
    """Analytical settings for spatial connectivity, independent of model rules."""

    group_distance: float = DEFAULT_GROUP_DISTANCE

    def __post_init__(self) -> None:
        """
        Validate the inclusive connection distance in body lengths.

        :raises ValueError: The group distance is negative or non-finite.
        """
        if not isfinite(self.group_distance) or self.group_distance < 0:
            raise ValueError("Group distance must be finite and non-negative.")


@dataclass(frozen=True)
class SpatialGroups:
    """Spatial connectivity at one simulation step.

    Membership maps fish indices to component IDs, which index components.
    Components contain fish indices in ascending order and are ordered by their
    lowest fish index. IDs are local to this snapshot. Connections contain
    each directly connected pair once, indexed by fish.
    """

    step: int
    settings: SpatialGroupSettings
    membership: tuple[int, ...]
    components: tuple[tuple[int, ...], ...]
    connections: tuple[tuple[int, int], ...]

    persistent_ids: tuple[int | None, ...] = ()

    def display_id(self, component_id: int) -> int:
        """Resolve a multi-fish component's identifier for presentation.

        :param component_id: Snapshot-local component index.
        :return: Persistent identifier when assigned, otherwise the component ID.
        """
        if self.persistent_ids:
            group_id = self.persistent_ids[component_id]
            if group_id is not None:
                return group_id

        return component_id

    @property
    def component_sizes(self) -> tuple[int, ...]:
        """
        Give the size of every component, including isolated fish.

        :return: Sizes indexed by snapshot-local component ID.
        """
        return tuple(len(component) for component in self.components)

    @property
    def group_count(self) -> int:
        """
        Count spatial groups containing at least two fish.

        :return: Number of multi-individual groups.
        """
        return sum(size > 1 for size in self.component_sizes)

    @property
    def singleton_count(self) -> int:
        """
        Count fish with no direct spatial connections.

        :return: Number of single-individual components.
        """
        return len(self.components) - self.group_count


def pair_distances(
    positions: FloatArray, periodic_size: FloatArray | None
) -> FloatArray:
    """
    Calculate distances between all pairs of fish in the arena.

    :param positions: Cartesian positions in BL.
    :param periodic_size: Arena extents in BL, or None for enclosed boundaries.
    :return: Symmetric distance matrix in BL, including zero self-distances.
    """
    offsets = positions[:, None, :] - positions[None, :, :]

    # The nearest periodic image may be across one or both arena edges.
    if periodic_size is not None:
        offsets -= periodic_size * np.rint(offsets / periodic_size)

    return np.hypot(offsets[..., 0], offsets[..., 1])


def identify_groups(
    snapshot: Snapshot,
    config: Configuration,
    settings: SpatialGroupSettings = SpatialGroupSettings(),
) -> SpatialGroups:
    """
    Identify connected components from the positions in a snapshot.

    :param snapshot: Snapshot with Cartesian positions in BL.
    :param config: Simulation settings defining the arena and its boundaries.
    :param settings: Analytical settings defining the inclusive connection distance.
    :return: Snapshot-local membership, components and direct connections.
    :raises ValueError: Positions are malformed or outside the arena, or the step
        is invalid.
    """
    positions = np.asarray(snapshot.positions, dtype=float)
    arena_size = np.array([config.width, config.height], dtype=float)
    if positions.ndim != 2 or positions.shape[1] != 2:
        raise ValueError("A snapshot must have an (N, 2) position array.")

    if not np.isfinite(positions).all():
        raise ValueError("Snapshot positions must be finite.")

    if np.any(positions < 0) or np.any(positions > arena_size):
        raise ValueError("Snapshot positions must lie within the arena.")

    if type(snapshot.step) is not int or snapshot.step < 0:
        raise ValueError("The snapshot step must be a non-negative integer.")

    # Link two fish directly when their separation is at or below the threshold.
    # In a periodic arena, use the shortest separation across the wrapping edges.
    # Each link works in both directions, and a fish cannot link to itself.
    periodic_size = arena_size if config.boundary is Boundary.PERIODIC else None
    connected = pair_distances(positions, periodic_size) <= settings.group_distance
    np.fill_diagonal(connected, False)

    # Keep both directions available for the search, but report each direct
    # pair only once. Fish in the same group may have no direct link.
    connections = tuple(
        (int(first), int(second))
        for first, second in np.argwhere(np.triu(connected, 1))
    )

    # Start each component from the lowest-index fish still unassigned.
    # This makes component IDs repeatable for the same snapshot and threshold.
    membership = [-1] * len(positions)
    components = []
    for fish in range(len(positions)):
        if membership[fish] != -1:
            continue

        component_id = len(components)
        membership[fish] = component_id
        pending = [fish]
        members = []

        # Explore the direct neighbours of every fish reached from the starting
        # fish. If A links to B and B links to C, exploring B brings C into the
        # group even when A and C are too far apart to link directly. A few
        # bridging fish can therefore join two otherwise distinct concentrations.
        while pending:
            member = pending.pop()
            members.append(member)
            for neighbour_index in np.flatnonzero(connected[member]):
                neighbour = int(neighbour_index)

                # Assign membership as soon as a fish is found. Several fish
                # may link to that same neighbour, but its own links need to
                # be explored only once.
                if membership[neighbour] == -1:
                    membership[neighbour] = component_id
                    pending.append(neighbour)

        # Once there are no more links to follow, the component is complete.
        # A starting fish with no links is retained as a singleton. List the
        # members in snapshot order regardless of the path the search took.
        components.append(tuple(sorted(members)))

    return SpatialGroups(
        snapshot.step, settings, tuple(membership), tuple(components), connections
    )
