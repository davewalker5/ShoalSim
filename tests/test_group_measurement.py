"""Validate group behaviour against controlled spatial and heading arrangements."""

import numpy as np
import pytest

from shoalsim.analysis.group_measurement import GroupAnalysis, measure_groups
from shoalsim.analysis.measurement import measure
from shoalsim.model.configuration import Boundary, Configuration
from shoalsim.model.spatial import SpatialGroupSettings, identify_groups
from shoalsim.model.state import Snapshot


def _measure_sample(
    snapshot: Snapshot, config: Configuration, distance: float
) -> GroupAnalysis:
    """
    Identify and measure groups at the chosen spatial connection distance.

    :param snapshot: Synthetic sample in arena coordinates and radians.
    :param config: Arena and simulation parameters.
    :param distance: Inclusive connection threshold in body lengths.
    :return: Spatial and behavioural measurements for the sample.
    """
    groups = identify_groups(snapshot, config, SpatialGroupSettings(distance))
    return measure_groups(snapshot, config, groups)


def test_unequal_aligned_groups_and_singleton() -> None:
    """Distinguish internally aligned groups moving in opposite directions."""
    config = Configuration(population=6)
    snapshot = Snapshot(
        np.array([[2, 2], [30, 2], [30.5, 2], [50, 2], [50.5, 2], [51, 2]]),
        np.array([0, 0, 0, np.pi, np.pi, np.pi]),
        10,
    )
    result = _measure_sample(snapshot, config, 0.5)
    assert result.step == 10
    assert result.population_size == 6
    assert result.group_count == 2
    assert result.singleton_count == 1
    assert result.grouped_fraction == pytest.approx(5 / 6)
    assert result.largest_group_size == 3
    assert result.largest_group_fraction == pytest.approx(0.5)
    assert result.mean_group_size == pytest.approx(2.5)
    assert result.group_sizes == (2, 3)
    assert tuple(group.component_id for group in result.groups) == (1, 2)
    first, second = (group.behaviour for group in result.groups)
    assert first.polarisation == second.polarisation == pytest.approx(1)
    assert measure(snapshot, config).polarisation == pytest.approx(0)
    assert first.mean_nearest_neighbour_distance == pytest.approx(0.5)
    assert second.mean_speed == pytest.approx(config.speed)
    assert (first.close_encounters, second.close_encounters) == (1, 2)
    assert result.aggregate.close_encounters == 3

    spread = result.aggregate.radius_of_gyration
    first_spread = 0.25
    second_spread = np.sqrt(1 / 6)
    assert first.radius_of_gyration == pytest.approx(first_spread)
    assert second.radius_of_gyration == pytest.approx(second_spread)
    assert spread.group_weighted == pytest.approx((first_spread + second_spread) / 2)
    assert spread.individual_weighted == pytest.approx(
        (2 * first_spread + 3 * second_spread) / 5
    )


def test_periodic_mill_and_coincident_group() -> None:
    """Measure a mill across a seam and omit undefined rotation from both means."""
    config = Configuration(population=6, width=20, height=20)
    snapshot = Snapshot(
        np.array([[1, 5], [0, 6], [19, 5], [0, 4], [10, 10], [10, 10]]),
        np.array([np.pi / 2, np.pi, -np.pi / 2, 0, 0, 0]),
        0,
    )
    result = _measure_sample(snapshot, config, 1.5)
    mill, coincident = (group.behaviour for group in result.groups)
    assert mill.polarisation == pytest.approx(0)
    assert mill.rotational_order == pytest.approx(1)
    assert mill.radius_of_gyration == pytest.approx(1)
    assert mill.mean_nearest_neighbour_distance == pytest.approx(np.sqrt(2))
    assert coincident.rotational_order is None
    assert coincident.radius_of_gyration == pytest.approx(0)
    assert coincident.close_encounters == 1
    assert result.aggregate.rotational_order.group_weighted == pytest.approx(1)
    assert result.aggregate.rotational_order.individual_weighted == pytest.approx(1)


def test_ambiguous_periodic_centre() -> None:
    """Leave both centred measurements unavailable for a tied periodic centre."""
    config = Configuration(population=2, width=10, height=10)
    snapshot = Snapshot(np.array([[0, 5], [5, 5]]), np.zeros(2), 0)
    result = _measure_sample(snapshot, config, 5)
    behaviour = result.groups[0].behaviour
    assert behaviour.radius_of_gyration is None
    assert behaviour.rotational_order is None
    assert result.aggregate.radius_of_gyration.individual_weighted is None
    assert result.aggregate.rotational_order.group_weighted is None


@pytest.mark.parametrize("population", [0, 2])
def test_no_multifish_groups(population: int) -> None:
    """
    Report absent groups and unavailable means, including for an empty arena.

    :param population: Number of mutually isolated fish in the sample.
    """
    positions = np.array([[2, 2], [10, 2]])[:population]
    config = Configuration(population=2)
    result = _measure_sample(Snapshot(positions, np.zeros(population), 0), config, 1)
    assert result.population_size == result.singleton_count == population
    assert result.group_count == result.largest_group_size == 0
    expected_fraction = 0 if population else None
    assert result.grouped_fraction == result.largest_group_fraction == expected_fraction
    assert result.mean_group_size is None
    assert not result.group_sizes
    assert result.aggregate.polarisation.group_weighted is None
    assert result.aggregate.polarisation.individual_weighted is None
    assert result.aggregate.close_encounters == 0


def test_encounters_between_singletons_only_count_for_population() -> None:
    """Keep cross-component pairs out of the total even if they meet the threshold."""
    config = Configuration(population=2)
    snapshot = Snapshot(np.array([[2, 2], [2.5, 2]]), np.zeros(2), 0)
    result = _measure_sample(snapshot, config, 0.25)
    assert measure(snapshot, config).close_encounters == 1
    assert result.aggregate.close_encounters == 0


def test_reject_mismatched_samples_and_invalid_thresholds() -> None:
    """Reject stale connectivity and invalid thresholds even with no groups."""
    config = Configuration(population=1)
    positions = np.array([[2, 2]])
    sample = Snapshot(positions, np.zeros(1), 0)
    groups = identify_groups(sample, config)
    with pytest.raises(ValueError, match="sample step"):
        measure_groups(Snapshot(positions, np.zeros(1), 10), config, groups)

    with pytest.raises(ValueError, match="Encounter distance"):
        measure_groups(sample, config, groups, float("nan"))


@pytest.mark.parametrize(
    ("boundary", "positions", "expected"),
    [
        (Boundary.ENCLOSED, ((2, 4), (6, 10)), (4, 7, 4, 6)),
        (Boundary.PERIODIC, ((99, 59), (1, 1)), (0, 0, 2, 2)),
        (Boundary.PERIODIC, ((0, 4), (50, 10)), (None, 7, 50, 6)),
        (Boundary.PERIODIC, ((100, 0), (0, 60)), (0, 0, 0, 0)),
    ],
)
def test_group_geometry(
    boundary: Boundary,
    positions: tuple[tuple[int, int], ...],
    expected: tuple[int | None, ...],
) -> None:
    """Measure geometry at walls, periodic seams and ambiguous centres.

    :param boundary: Boundary mode of the arena.
    :param positions: Fish coordinates in BL.
    :param expected: Expected centre X, centre Y, X extent and Y extent in BL.
    """
    config = Configuration(population=2, width=100, height=60, boundary=boundary)
    snapshot = Snapshot(np.array(positions, dtype=float), np.zeros(2), 0)
    (group,) = _measure_sample(snapshot, config, 55).groups
    geometry = group.geometry
    assert geometry is not None
    values = (
        geometry.centre_x,
        geometry.centre_y,
        geometry.extent_x,
        geometry.extent_y,
    )
    assert values == pytest.approx(expected)
