"""Measure spatial structure and within-group behaviour at one replay sample."""

from dataclasses import dataclass
from math import isfinite

import numpy as np

from shoalsim.analysis.measurement import (
    DEFAULT_ENCOUNTER_DISTANCE,
    Measurements,
    group_centre_coordinates,
    measure,
)
from shoalsim.model.configuration import Boundary, Configuration
from shoalsim.model.spatial import SpatialGroups
from shoalsim.model.state import FloatArray, Snapshot

GROUP_GEOMETRY_HEADERS = (
    "Centre X (BL)",
    "Centre Y (BL)",
    "X extent (BL)",
    "Y extent (BL)",
)


@dataclass(frozen=True)
class GroupGeometry:
    """Axis-aligned group geometry in BL, with independently optional centres."""

    centre_x: float | None
    centre_y: float | None
    extent_x: float
    extent_y: float


def _measure_geometry(
    positions: FloatArray, periodic_size: FloatArray | None
) -> GroupGeometry:
    """Calculate the centre and shortest axis-aligned spans containing the fish.

    :param positions: Non-empty Cartesian positions of the group members in BL.
    :param periodic_size: Arena dimensions in BL, or None for enclosed boundaries.
    :return: Measured centre and extents in BL.
    """
    centre_x, centre_y = group_centre_coordinates(positions, periodic_size)
    if periodic_size is None:
        extents = np.ptp(positions, axis=0)
    else:
        # Cutting each wraparound axis at its largest empty gap yields the
        # shortest interval containing all fish, even if the centre is ambiguous.
        ordered = np.sort(positions % periodic_size, axis=0)
        # A cut at the gap across the seam leaves the direct span. A cut at
        # an internal gap leaves the arena length minus that gap.
        direct_span = ordered[-1] - ordered[0]
        largest_internal_gap = np.diff(ordered, axis=0).max(axis=0)
        extents = np.minimum(direct_span, periodic_size - largest_internal_gap)

    return GroupGeometry(centre_x, centre_y, float(extents[0]), float(extents[1]))


@dataclass(frozen=True)
class GroupMeasurement:
    """Measurements and identifiers for one multi-fish component."""

    component_id: int
    size: int
    behaviour: Measurements
    persistent_id: int | None = None
    geometry: GroupGeometry | None = None

    @property
    def display_id(self) -> int:
        """Return the identifier used for labels and colours."""
        return self.component_id if self.persistent_id is None else self.persistent_id


@dataclass(frozen=True)
class WeightedMeans:
    """Means across groups with defined readings, or None if none qualify."""

    group_weighted: float | None
    individual_weighted: float | None


@dataclass(frozen=True)
class AggregateBehaviour:
    """Within-group means and the total number of within-group encounter pairs."""

    polarisation: WeightedMeans
    rotational_order: WeightedMeans
    mean_nearest_neighbour_distance: WeightedMeans
    radius_of_gyration: WeightedMeans
    mean_speed: WeightedMeans
    close_encounters: int


@dataclass(frozen=True)
class GroupAnalysis:
    """Spatial structure and behaviour of groups of at least two fish.

    Singletons contribute to population size and singleton count. The size
    distribution contains one entry per multi-fish group, in component order.
    Population fractions are unavailable for an empty population. Mean group
    size is unavailable whenever there are no multi-fish groups.
    """

    step: int
    population_size: int
    singleton_count: int
    grouped_fraction: float | None
    largest_group_size: int
    largest_group_fraction: float | None
    mean_group_size: float | None
    group_sizes: tuple[int, ...]
    groups: tuple[GroupMeasurement, ...]
    aggregate: AggregateBehaviour

    @property
    def group_count(self) -> int:
        """
        Count the multi-fish groups in this sample.

        :return: Number of groups with at least two members.
        """
        return len(self.groups)

    @property
    def grouped_count(self) -> int:
        """
        Count fish belonging to groups of at least two.

        :return: Population size excluding singleton components.
        """
        return self.population_size - self.singleton_count


def _weighted_means(groups: tuple[GroupMeasurement, ...], field: str) -> WeightedMeans:
    """
    Compare the typical group with the typical grouped individual's group.

    :param groups: Measured multi-fish groups in one sample.
    :param field: Continuous measurement to average over defined readings.
    :return: Means giving each eligible group equal weight or weight by size.
    """
    values = []
    sizes = []
    for group in groups:
        value = getattr(group.behaviour, field)
        if value is not None:
            values.append(value)
            sizes.append(group.size)

    if not values:
        return WeightedMeans(None, None)

    return WeightedMeans(
        float(np.mean(values)), float(np.average(values, weights=sizes))
    )


def measure_groups(
    snapshot: Snapshot,
    config: Configuration,
    spatial_groups: SpatialGroups,
    encounter_distance: float = DEFAULT_ENCOUNTER_DISTANCE,
) -> GroupAnalysis:
    """
    Measure each multi-fish group using its own position and heading arrays.

    Pair metrics consider only members of the same group. Centred metrics use
    the group's own centre with the population metric's periodic conventions.
    In particular, a tied periodic centre makes both centred metrics unavailable
    and a coincident group has zero spread and no defined rotational order.
    Encounter counts can be added across groups because their pairs are disjoint.

    :param snapshot: Fish positions in BL, headings in radians and sample step.
    :param config: Recorded boundary conditions, arena dimensions and speed.
    :param spatial_groups: Connectivity produced by identify_groups for this snapshot.
    :param encounter_distance: Strict upper bound for close encounters in BL.
    :return: Sample-local group measurements, structure and aggregate behaviour.
    :raises ValueError: The threshold or snapshot is invalid, or the group step differs.
    """
    if not isfinite(encounter_distance) or encounter_distance < 0:
        raise ValueError("Encounter distance must be finite and non-negative.")

    population = len(spatial_groups.membership)
    if snapshot.positions.shape != (population, 2) or snapshot.headings.shape != (
        population,
    ):
        raise ValueError("Snapshot arrays must match the size of the group membership.")

    if type(snapshot.step) is not int or snapshot.step < 0:
        raise ValueError("The snapshot step must be a non-negative integer.")

    if not np.isfinite(snapshot.headings).all():
        raise ValueError("Snapshot headings must be finite.")

    # A fish can change groups between samples, so use connectivity from the
    # same recorded step as its position and heading.
    if spatial_groups.step != snapshot.step:
        raise ValueError("Spatial groups must belong to the measured sample step.")

    # A group represents an association of at least two fish. Isolated fish
    # still contribute to the population totals.
    periodic_size = (
        np.array([config.width, config.height], dtype=float)
        if config.boundary is Boundary.PERIODIC
        else None
    )
    measurements = []
    for component_id, members in enumerate(spatial_groups.components):
        if len(members) < 2:
            continue

        # Use the group's own centre and candidate neighbours while retaining
        # the recorded arena boundaries, including wraparound where enabled.
        indices = np.array(members, dtype=np.intp)
        subset = Snapshot(
            snapshot.positions[indices],
            snapshot.headings[indices],
            snapshot.step,
            speeds=snapshot.speeds[indices] if snapshot.speeds is not None else None,
        )
        behaviour = measure(subset, config, encounter_distance)
        persistent_id = (
            spatial_groups.persistent_ids[component_id]
            if spatial_groups.persistent_ids
            else None
        )
        measurements.append(
            GroupMeasurement(
                component_id,
                len(members),
                behaviour,
                persistent_id,
                _measure_geometry(subset.positions, periodic_size),
            )
        )

    groups = tuple(measurements)
    sizes = tuple(group.size for group in groups)
    grouped_count = sum(sizes)
    largest_size = max(sizes, default=0)

    # Equal weighting describes the typical group. Weighting by size describes
    # the group experienced by a typical grouped fish. Both use only groups
    # with a defined reading for the metric.
    aggregate = AggregateBehaviour(
        polarisation=_weighted_means(groups, "polarisation"),
        rotational_order=_weighted_means(groups, "rotational_order"),
        mean_nearest_neighbour_distance=_weighted_means(
            groups, "mean_nearest_neighbour_distance"
        ),
        radius_of_gyration=_weighted_means(groups, "radius_of_gyration"),
        mean_speed=_weighted_means(groups, "mean_speed"),
        # Each pair belongs to at most one group, so totals can be added.
        close_encounters=sum(group.behaviour.close_encounters for group in groups),
    )

    # Population fractions include isolated fish in their denominator. Mean
    # group size describes only multi-fish groups and requires at least one.
    return GroupAnalysis(
        step=snapshot.step,
        population_size=population,
        singleton_count=population - grouped_count,
        grouped_fraction=grouped_count / population if population else None,
        largest_group_size=largest_size,
        largest_group_fraction=largest_size / population if population else None,
        mean_group_size=grouped_count / len(groups) if groups else None,
        group_sizes=sizes,
        groups=groups,
        aggregate=aggregate,
    )
