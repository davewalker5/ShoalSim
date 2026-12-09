"""Source-independent behavioural measurements of coherent snapshots."""

from dataclasses import dataclass
from math import isfinite

import numpy as np

from shoalsim.model.configuration import Boundary, Configuration
from shoalsim.model.spatial import pair_distances
from shoalsim.model.state import FloatArray, Snapshot

METRIC_VERSION = 3
DEFAULT_MEASUREMENT_INTERVAL = 10
DEFAULT_ENCOUNTER_DISTANCE = 1.0
_CENTRE_TOLERANCE = 1e-12
_PERIODIC_VARIANCE_TOLERANCE = 1e-12


@dataclass(frozen=True)
class Measurements:
    """A single observation. None denotes an unavailable measurement."""

    step: int
    encounter_distance: float
    polarisation: float | None
    rotational_order: float | None
    mean_nearest_neighbour_distance: float | None
    radius_of_gyration: float | None
    mean_speed: float | None
    close_encounters: int


def _periodic_centre(coordinates: FloatArray) -> float | None:
    """
    Minimise the mean squared minimum-image distance along one periodic axis.

    :param coordinates: Positions expressed as fractions of the axis length.
    :return: Centre in axis-length units, or None for tied minima.
    """
    ordered = np.sort(coordinates % 1.0)
    population = ordered.size
    split = np.arange(population)
    prefix = np.concatenate(([0.0], np.cumsum(ordered[:-1])))

    # Try each way of cutting the wraparound axis between successive fish.
    # Unwrapping at each cut puts those fish on one line, where the ordinary
    # mean minimises their mean squared distance to the centre. Running sums
    # let us compare the spread for each cut without rebuilding the positions.
    means = ordered.mean() + split / population
    variances = (2 * prefix + split) / population - means**2

    # The original mean squared position is common to every cut, so only
    # the terms that change are needed to rank the spreads.
    best = int(np.argmin(variances))
    tied = variances - variances[best] <= _PERIODIC_VARIANCE_TOLERANCE
    # Equally compact arrangements leave no unique centre on this axis.
    if np.count_nonzero(tied) > 1:
        return None

    return float(means[best] % 1.0)


def group_centre_coordinates(
    positions: FloatArray, periodic_size: FloatArray | None
) -> tuple[float | None, float | None]:
    """Find the least-squares centre independently along each Cartesian axis.

    :param positions: Non-empty group positions in BL.
    :param periodic_size: Arena dimensions in BL, or None for enclosed boundaries.
    :return: X and Y coordinates in BL, with None on any ambiguous axis.
    """
    if periodic_size is None:
        x, y = positions.mean(axis=0)
        return float(x), float(y)

    # Squared distance is the sum of the squared offsets on the two axes.
    fractions = positions / periodic_size
    centre_x = _periodic_centre(fractions[:, 0])
    centre_y = _periodic_centre(fractions[:, 1])
    return (
        centre_x * float(periodic_size[0]) if centre_x is not None else None,
        centre_y * float(periodic_size[1]) if centre_y is not None else None,
    )


def group_centre(
    positions: FloatArray, periodic_size: FloatArray | None
) -> FloatArray | None:
    """
    Find the least-squares centre of a non-empty set of positions.

    :param positions: Cartesian positions in BL.
    :param periodic_size: Arena extents in BL, or None for enclosed boundaries.
    :return: Cartesian centre in BL, or None if the periodic centre is ambiguous.
    """
    centre_x, centre_y = group_centre_coordinates(positions, periodic_size)
    if centre_x is None or centre_y is None:
        return None

    return np.array([centre_x, centre_y])


def heading_vectors(headings: FloatArray) -> FloatArray:
    """Convert Cartesian headings in radians to unit vectors."""
    return np.column_stack((np.cos(headings), np.sin(headings)))


def _centre_offsets(
    positions: FloatArray, periodic_size: FloatArray | None
) -> FloatArray | None:
    """Find minimum-image offsets in BL from the least-squares centre."""
    centre = group_centre(positions, periodic_size)
    if centre is None:
        return None

    offsets = positions - centre
    if periodic_size is not None:
        offsets -= np.rint(offsets / periodic_size) * periodic_size

    return offsets


def _centre_metrics(
    offsets: FloatArray | None, directions: FloatArray
) -> tuple[float | None, float | None]:
    """
    Measure signed tangential alignment and radial spread.

    :param offsets: Centred positions in BL, or None for an ambiguous centre.
    :param directions: Unit heading vectors.
    :return: Rotational order and radius of gyration in BL.
    """
    if offsets is None:
        return None, None

    # Radius of gyration measures spatial spread as the root mean square
    # distance to the centre. A fish at the centre has no tangent, so it
    # contributes zero to rotational order.
    radii = np.hypot(offsets[:, 0], offsets[:, 1])
    radius_of_gyration = float(np.sqrt(np.mean(radii**2)))
    off_centre = radii > _CENTRE_TOLERANCE
    if not np.any(off_centre):
        return None, radius_of_gyration

    # Project each heading onto its counterclockwise tangent. Opposite
    # circulation directions cancel in the group average, whose magnitude
    # measures how coherently the fish are circulating in either direction.
    cross = offsets[:, 0] * directions[:, 1] - offsets[:, 1] * directions[:, 0]
    contributions = np.divide(cross, radii, out=np.zeros_like(radii), where=off_centre)
    rotational_order = min(1.0, abs(float(contributions.mean())))
    return rotational_order, radius_of_gyration


def _pair_metrics(
    positions: FloatArray, periodic_size: FloatArray | None, encounter_distance: float
) -> tuple[float | None, int]:
    """
    Measure nearest-neighbour spacing and count distinct nearby pairs.

    :param positions: Fish positions in BL.
    :param periodic_size: Arena extents in BL, or None for enclosed boundaries.
    :param encounter_distance: Strict upper bound for close encounters in BL.
    :return: Mean nearest-neighbour distance in BL and count of pairs.
    """
    # A fish needs another fish to have a nearest neighbour or an encounter.
    if len(positions) < 2:
        return None, 0

    distances = pair_distances(positions, periodic_size)

    # A fish cannot be its own nearest neighbour or encounter partner.
    np.fill_diagonal(distances, np.inf)

    # Count each pair strictly inside the threshold once, regardless of
    # which fish in the pair is considered first.
    encounters = int(np.count_nonzero(distances < encounter_distance)) // 2
    return float(distances.min(axis=1).mean()), encounters


def measure(
    snapshot: Snapshot,
    config: Configuration,
    encounter_distance: float = DEFAULT_ENCOUNTER_DISTANCE,
) -> Measurements:
    """
    Measure a snapshot using its arena and recorded or configured fish speeds.

    :param snapshot: Finite Cartesian positions in BL and headings in radians.
    :param config: Applied simulation settings for the snapshot.
    :param encounter_distance: Non-negative finite strict encounter threshold in BL.
    :return: Measurements with the source step and applied encounter threshold.
    :raises ValueError: The threshold or snapshot data are invalid.
    """
    if not isfinite(encounter_distance) or encounter_distance < 0:
        raise ValueError("Encounter distance must be finite and non-negative.")

    positions = np.asarray(snapshot.positions, dtype=float)
    headings = np.asarray(snapshot.headings, dtype=float)
    arena_size = np.array([config.width, config.height], dtype=float)
    if headings.ndim != 1 or positions.shape != (headings.size, 2):
        raise ValueError(
            "A snapshot must have an (N, 2) position and an (N,) heading array."
        )

    if not np.isfinite(headings).all() or not np.isfinite(positions).all():
        raise ValueError("Snapshot positions and headings must be finite.")

    if np.any(positions < 0) or np.any(positions > arena_size):
        raise ValueError("Snapshot positions must lie within the arena.")

    if type(snapshot.step) is not int or snapshot.step < 0:
        raise ValueError("The snapshot step must be a non-negative integer.")

    speeds = snapshot.speeds
    if speeds is not None and (
        speeds.shape != headings.shape
        or not np.isfinite(speeds).all()
        or np.any(speeds < 0)
    ):
        raise ValueError(
            "A snapshot must have one finite, non-negative speed per fish."
        )

    if not len(positions):
        return Measurements(
            snapshot.step, encounter_distance, None, None, None, None, None, 0
        )

    # Use the same arena geometry for group spread and pair distances.
    periodic_size = arena_size if config.boundary is Boundary.PERIODIC else None
    directions = heading_vectors(headings)

    # Aligned headings reinforce each other. Opposing headings cancel, making
    # the length of the mean heading a measure of group-wide alignment.
    polarisation = min(1.0, float(np.linalg.norm(directions.mean(axis=0))))
    rotation, spread = _centre_metrics(
        _centre_offsets(positions, periodic_size), directions
    )
    spacing, encounters = _pair_metrics(positions, periodic_size, encounter_distance)

    # Use the actual speeds when fish can accelerate independently.
    mean_speed = config.speed if speeds is None else float(speeds.mean())
    return Measurements(
        snapshot.step,
        encounter_distance,
        polarisation,
        rotation,
        spacing,
        spread,
        mean_speed,
        encounters,
    )
