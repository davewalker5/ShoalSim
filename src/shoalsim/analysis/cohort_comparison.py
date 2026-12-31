"""Compare fixed cohorts in a shared spatial and temporal representation."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from math import acos, degrees, fsum, hypot, isclose

import numpy as np

from shoalsim.analysis.cohort import (
    CohortSample,
    GroupContext,
    measure_cohort,
)
from shoalsim.analysis.cohort_coordinates import (
    POSITION_TOLERANCE_BL,
    centroid,
    link_positions,
    local_positions,
)
from shoalsim.model.configuration import Boundary
from shoalsim.model.state import FloatArray, Snapshot
from shoalsim.persistence.recording import RunRecording

SPEED_TOLERANCE_BL_PER_S = 1e-9
DIRECTION_TOLERANCE = 1e-12
RATE_RECONCILIATION_BL_PER_S = 1e-8
DISTANCE_RECONCILIATION_BL = 1e-8
RECONCILIATION_RELATIVE_TOLERANCE = 1e-9


@dataclass(frozen=True)
class ComparisonSample:
    """Simultaneous shared-image geometry and directional radial bounds."""

    time_s: float
    attraction_radius_bl: float
    a_x_bl: float | None = None
    a_y_bl: float | None = None
    b_x_bl: float | None = None
    b_y_bl: float | None = None
    relative_x_bl: float | None = None
    relative_y_bl: float | None = None
    separation_bl: float | None = None
    a_gyration_bl: float | None = None
    b_gyration_bl: float | None = None
    a_max_radius_bl: float | None = None
    b_max_radius_bl: float | None = None
    a_to_b_bound_bl: float | None = None
    b_to_a_bound_bl: float | None = None
    a_to_b_margin_bl: float | None = None
    b_to_a_margin_bl: float | None = None
    a_to_b_status: str = "unavailable"
    b_to_a_status: str = "unavailable"
    trajectory_segment: int | None = None
    spatially_unwrapped: bool | None = None
    spatial_issue: str | None = None
    interval_issue: str | None = None


@dataclass(frozen=True)
class ComparisonInterval:
    """Finite-interval centroid motion and signed separation attribution."""

    start_s: float
    end_s: float
    duration_s: float
    midpoint_s: float
    a_vx_bl_per_s: float | None = None
    a_vy_bl_per_s: float | None = None
    b_vx_bl_per_s: float | None = None
    b_vy_bl_per_s: float | None = None
    weight_x: float | None = None
    weight_y: float | None = None
    weight_magnitude: float | None = None
    separation_change_bl: float | None = None
    separation_rate_bl_per_s: float | None = None
    separation_trend: str = "unavailable"
    a_rate_bl_per_s: float | None = None
    b_rate_bl_per_s: float | None = None
    a_change_bl: float | None = None
    b_change_bl: float | None = None
    a_angle_deg: float | None = None
    b_angle_deg: float | None = None
    a_angle_issue: str | None = None
    b_angle_issue: str | None = None
    rate_residual_bl_per_s: float | None = None
    issue: str | None = None


@dataclass(frozen=True)
class Comparison:
    """Individual analyses and their aligned comparison series."""

    cohort_a: list[CohortSample]
    cohort_b: list[CohortSample]
    samples: list[ComparisonSample]
    intervals: list[ComparisonInterval]


def _geometry(
    row: ComparisonSample, positions: FloatArray, size_a: int
) -> ComparisonSample:
    """Measure centroid separation and upper bounds in the validated image.

    :param row: Sample time, threshold and coordinate diagnostics.
    :param positions: Common positions in BL, ordered by cohort.
    :param size_a: Number of members of the first cohort.
    :return: Sample with both directional bounds and threshold assessments.
    """
    positions_a, positions_b = positions[:size_a], positions[size_a:]
    a_x, a_y = centroid(positions_a)
    b_x, b_y = centroid(positions_b)
    offsets_a = positions_a - (a_x, a_y)
    offsets_b = positions_b - (b_x, b_y)
    radii_a = np.hypot(*offsets_a.T)
    radii_b = np.hypot(*offsets_b.T)
    gyration_a = float(np.sqrt(np.mean(radii_a**2)))
    gyration_b = float(np.sqrt(np.mean(radii_b**2)))
    max_a, max_b = float(radii_a.max()), float(radii_b.max())
    relative_x, relative_y = b_x - a_x, b_y - a_y
    separation = hypot(relative_x, relative_y)

    # The nearest distance cannot exceed the RMS distance to the target.
    # The source's outermost member sets the conservative offset from its centre.
    a_to_b = hypot(separation + max_a, gyration_b)
    b_to_a = hypot(separation + max_b, gyration_a)
    a_margin, b_margin = (
        row.attraction_radius_bl - a_to_b,
        row.attraction_radius_bl - b_to_a,
    )
    return replace(
        row,
        a_x_bl=a_x,
        a_y_bl=a_y,
        b_x_bl=b_x,
        b_y_bl=b_y,
        relative_x_bl=relative_x,
        relative_y_bl=relative_y,
        separation_bl=separation,
        a_gyration_bl=gyration_a,
        b_gyration_bl=gyration_b,
        a_max_radius_bl=max_a,
        b_max_radius_bl=max_b,
        a_to_b_bound_bl=a_to_b,
        b_to_a_bound_bl=b_to_a,
        a_to_b_margin_bl=a_margin,
        b_to_a_margin_bl=b_margin,
        a_to_b_status="guaranteed"
        if a_margin > POSITION_TOLERANCE_BL
        else "inconclusive",
        b_to_a_status="guaranteed"
        if b_margin > POSITION_TOLERANCE_BL
        else "inconclusive",
    )


def _shared_samples(
    recording: RunRecording,
    snapshots: Sequence[Snapshot],
    members: tuple[int, ...],
    size_a: int,
) -> list[ComparisonSample]:
    """Build locally compact shared samples and link uniquely reachable images.

    :param recording: Arena, travel limits and nominal sampling cadence.
    :param snapshots: Consecutive observations in recorded order.
    :param members: Fixed IDs, with cohort A followed by B.
    :param size_a: Number of IDs belonging to A.
    :return: Local geometry and explicit breaks in the shared trajectories.
    """
    config = recording.config
    arena = np.array([config.width, config.height])
    periodic = config.boundary is Boundary.PERIODIC
    maximum_speed = config.escape_speed if config.escape_speed_enabled else config.speed
    indices = list(members)
    previous_positions = None
    previous_step = None
    segment = 0
    rows = []
    for snapshot in snapshots:
        recorded = snapshot.positions[indices]
        positions = local_positions(recorded, arena) if periodic else recorded
        spatial_issue = None
        interval_issue = None
        if positions is None:
            spatial_issue = (
                "combined cohorts have no unambiguous compact periodic image"
            )

        if previous_step is not None:
            steps = snapshot.step - previous_step
            if steps > recording.interval:
                interval_issue = "gap in recorded samples"
            elif positions is None or previous_positions is None:
                interval_issue = "shared centroid unavailable at an endpoint"
            elif periodic:
                # A single translation must link all fish in the union. If
                # each cohort needs its own shift, the local relative image
                # changed and the velocities and separations cannot be combined.
                linked, interval_issue = link_positions(
                    previous_positions,
                    positions,
                    arena,
                    maximum_speed * steps * config.time_step,
                )
                if linked is not None:
                    positions = linked

        row = ComparisonSample(
            snapshot.step * config.time_step,
            config.attraction_radius,
            spatial_issue=spatial_issue,
            interval_issue=interval_issue,
        )
        if positions is not None:
            if previous_positions is None or interval_issue is not None:
                segment += 1

            row = _geometry(
                replace(
                    row,
                    trajectory_segment=segment,
                    spatially_unwrapped=bool(
                        np.any(np.abs(positions - recorded) > POSITION_TOLERANCE_BL)
                    ),
                ),
                positions,
                size_a,
            )

        rows.append(row)
        previous_positions = positions
        previous_step = snapshot.step

    return rows


def _angle(
    vx: float, vy: float, wx: float, wy: float
) -> tuple[float | None, str | None]:
    """Measure the smaller angle between motion and the reference toward a cohort.

    :param vx: Horizontal velocity in BL/s.
    :param vy: Vertical velocity in BL/s.
    :param wx: Dimensionless horizontal reference component.
    :param wy: Dimensionless vertical reference component.
    :return: Degrees in [0, 180], or an explicit reason for unavailability.
    """
    direction = hypot(wx, wy)
    if direction <= DIRECTION_TOLERANCE:
        return None, "no interval reference direction"

    speed = hypot(vx, vy)
    if speed <= SPEED_TOLERANCE_BL_PER_S:
        return None, "centroid effectively stationary"

    cosine = (vx * wx + vy * wy) / (speed * direction)
    return degrees(acos(max(-1.0, min(1.0, cosine)))), None


def _interval(first: ComparisonSample, second: ComparisonSample) -> ComparisonInterval:
    """Decompose the observed distance change exactly over a recorded interval.

    :param first: Initial shared sample.
    :param second: Final shared sample.
    :return: Midpoint-timestamped rates, signed distances, angles and validity.
    :raises ValueError: Independently calculated net and attributed rates disagree.
    """
    elapsed = second.time_s - first.time_s
    row = ComparisonInterval(
        first.time_s,
        second.time_s,
        elapsed,
        first.time_s + elapsed / 2,
    )
    if second.interval_issue is not None:
        return replace(row, issue=second.interval_issue)

    distance_start, distance_end = first.separation_bl, second.separation_bl
    assert distance_start is not None and distance_end is not None
    a_vx = (second.a_x_bl - first.a_x_bl) / elapsed
    a_vy = (second.a_y_bl - first.a_y_bl) / elapsed
    b_vx = (second.b_x_bl - first.b_x_bl) / elapsed
    b_vy = (second.b_y_bl - first.b_y_bl) / elapsed
    change = distance_end - distance_start
    rate = change / elapsed
    trend = "unchanged"
    if abs(change) > POSITION_TOLERANCE_BL:
        trend = "divergence" if change > 0 else "convergence"

    row = replace(
        row,
        a_vx_bl_per_s=a_vx,
        a_vy_bl_per_s=a_vy,
        b_vx_bl_per_s=b_vx,
        b_vy_bl_per_s=b_vy,
        separation_change_bl=change,
        separation_rate_bl_per_s=rate,
        separation_trend=trend,
    )
    denominator = distance_end + distance_start
    if not denominator:
        reason = "coincident centroids at both endpoints"
        return replace(row, issue=reason, a_angle_issue=reason, b_angle_issue=reason)

    # The difference of squared lengths factors into the dot product of
    # the sum and difference of the endpoint vectors. Dividing by the sum
    # of lengths gives the exact change in length, even when direction turns.
    wx = (second.relative_x_bl + first.relative_x_bl) / denominator
    wy = (second.relative_y_bl + first.relative_y_bl) / denominator
    a_rate = -fsum((wx * a_vx, wy * a_vy))
    b_rate = fsum((wx * b_vx, wy * b_vy))
    net = fsum((a_rate, b_rate))
    if not isclose(
        net,
        rate,
        rel_tol=RECONCILIATION_RELATIVE_TOLERANCE,
        abs_tol=RATE_RECONCILIATION_BL_PER_S,
    ):
        raise ValueError(
            f"Separation rates failed to reconcile at {row.midpoint_s:g} s."
        )

    a_angle, a_issue = _angle(a_vx, a_vy, wx, wy)
    b_angle, b_issue = _angle(b_vx, b_vy, -wx, -wy)
    return replace(
        row,
        weight_x=wx,
        weight_y=wy,
        weight_magnitude=hypot(wx, wy),
        a_rate_bl_per_s=a_rate,
        b_rate_bl_per_s=b_rate,
        a_change_bl=a_rate * elapsed,
        b_change_bl=b_rate * elapsed,
        a_angle_deg=a_angle,
        b_angle_deg=b_angle,
        a_angle_issue=a_issue,
        b_angle_issue=b_issue,
        rate_residual_bl_per_s=net - rate,
    )


def compare_cohorts(
    recording: RunRecording,
    snapshots: tuple[Snapshot, ...],
    members_a: tuple[int, ...],
    members_b: tuple[int, ...],
    encounter_distance: float,
    context: GroupContext | None = None,
) -> Comparison:
    """Measure two disjoint fixed cohorts at the same recorded observations.

    :param recording: Source of the fish population, geometry and cadence.
    :param snapshots: Native recorded samples in the observation window.
    :param members_a: Unique zero-based member IDs of the first cohort.
    :param members_b: Unique zero-based member IDs of the second cohort.
    :param encounter_distance: Exclusive close encounter threshold in BL.
    :param context: Optional group assignments validated against the recording.
    :return: Both individual analyses and the shared sample and interval results.
    :raises ValueError: Sample coverage or cohort membership is invalid.
    """
    if not snapshots:
        raise ValueError("Cohort comparison requires at least one recorded sample.")

    overlap = sorted(set(members_a).intersection(members_b))
    if overlap:
        raise ValueError(f"Cohorts must be disjoint. Shared fish IDs: {overlap}.")

    readings_a = measure_cohort(
        recording, snapshots, members_a, encounter_distance, context
    )
    readings_b = measure_cohort(
        recording, snapshots, members_b, encounter_distance, context
    )
    samples = _shared_samples(
        recording, snapshots, (*sorted(members_a), *sorted(members_b)), len(members_a)
    )
    intervals = [_interval(first, second) for first, second in pairwise(samples)]
    return Comparison(readings_a, readings_b, samples, intervals)
