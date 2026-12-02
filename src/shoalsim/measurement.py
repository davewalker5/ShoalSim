"""Source-independent behavioural measurements of coherent snapshots."""

from dataclasses import dataclass
from math import isfinite

import numpy as np

from shoalsim.configuration import Boundary, Configuration
from shoalsim.state import FloatArray, Snapshot

METRIC_VERSION = 2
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
    # Each possible seam shifts the first entries by one full period.
    # Prefix sums give the change in the first and second moments at each seam.
    means = ordered.mean() + split / population
    variances = (2 * prefix + split) / population - means**2
    # The original second moment is common to every seam and cancels in comparisons.
    best = int(np.argmin(variances))
    tied = variances - variances[best] <= _PERIODIC_VARIANCE_TOLERANCE
    if np.count_nonzero(tied) > 1:
        return None

    return float(means[best] % 1.0)


def _centre_offsets(
    positions: FloatArray, periodic_size: FloatArray | None
) -> FloatArray | None:
    """
    Find Cartesian offsets from the least-squares group centre.

    :param positions: Non-empty positions in BL.
    :param periodic_size: Arena extents in BL, or None for enclosed boundaries.
    :return: Centred offsets, or None if the periodic centre is ambiguous.
    """
    if periodic_size is None:
        return positions - positions.mean(axis=0)

    # Squared minimum-image distances separate into independent axis terms.
    fractions = positions / periodic_size
    centre_x = _periodic_centre(fractions[:, 0])
    centre_y = _periodic_centre(fractions[:, 1])
    if centre_x is None or centre_y is None:
        return None

    offsets = fractions - np.array([centre_x, centre_y])
    return (offsets - np.rint(offsets)) * periodic_size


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

    radii = np.hypot(offsets[:, 0], offsets[:, 1])
    radius_of_gyration = float(np.sqrt(np.mean(radii**2)))
    off_centre = radii > _CENTRE_TOLERANCE
    if not np.any(off_centre):
        return None, radius_of_gyration
    # The 2D cross product is the heading projected onto the CCW tangent.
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
    if len(positions) < 2:
        return None, 0

    offsets = positions[:, None, :] - positions[None, :, :]
    if periodic_size is not None:
        offsets -= periodic_size * np.rint(offsets / periodic_size)

    distances = np.hypot(offsets[..., 0], offsets[..., 1])
    np.fill_diagonal(distances, np.inf)
    # The matrix includes each distinct pair twice.
    encounters = int(np.count_nonzero(distances < encounter_distance)) // 2
    return float(distances.min(axis=1).mean()), encounters


def measure(
    snapshot: Snapshot,
    config: Configuration,
    encounter_distance: float = DEFAULT_ENCOUNTER_DISTANCE,
) -> Measurements:
    """
    Measure a snapshot using its arena and configured constant swimming speed.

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

    if not len(positions):
        return Measurements(
            snapshot.step, encounter_distance, None, None, None, None, None, 0
        )

    periodic_size = arena_size if config.boundary is Boundary.PERIODIC else None
    directions = np.column_stack((np.cos(headings), np.sin(headings)))
    polarisation = min(1.0, float(np.linalg.norm(directions.mean(axis=0))))
    rotation, spread = _centre_metrics(
        _centre_offsets(positions, periodic_size), directions
    )
    spacing, encounters = _pair_metrics(positions, periodic_size, encounter_distance)
    return Measurements(
        snapshot.step,
        encounter_distance,
        polarisation,
        rotation,
        spacing,
        spread,
        config.speed,
        encounters,
    )
