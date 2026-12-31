"""Summarise sampled separation, radial guarantees and signed attribution."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import fsum, isclose

from shoalsim.analysis.cohort_comparison import (
    DISTANCE_RECONCILIATION_BL,
    RECONCILIATION_RELATIVE_TOLERANCE,
    ComparisonInterval,
    ComparisonSample,
)
from shoalsim.analysis.cohort_coordinates import POSITION_TOLERANCE_BL


@dataclass(frozen=True)
class CumulativeContribution:
    """Distance contributions from the window start, with explicit coverage."""

    time_s: float
    interval_count: int
    attributed_interval_count: int
    a_subtotal_bl: float
    b_subtotal_bl: float
    a_total_bl: float | None
    b_total_bl: float | None
    combined_total_bl: float | None
    observed_change_bl: float | None
    trajectory_segment: int | None
    status: str


@dataclass(frozen=True)
class Extreme:
    """A sampled distance extreme and all recorded times tied with it."""

    value_bl: float
    times_s: list[float]


@dataclass(frozen=True)
class RadialCoverage:
    """Coverage of the directional guarantee over sampled points."""

    maximum_bound: Extreme | None
    assessed_samples: int
    guaranteed_samples: int
    inconclusive_samples: int
    unavailable_samples: int
    status: str


@dataclass(frozen=True)
class PeriodSummary:
    """Endpoint change and signed attribution over a requested period."""

    start_s: float
    end_s: float
    sample_count: int
    interval_count: int
    attributed_interval_count: int
    attributed_duration_s: float
    start_separation_bl: float | None
    end_separation_bl: float | None
    observed_change_bl: float | None
    a_subtotal_bl: float
    b_subtotal_bl: float
    a_total_bl: float | None
    b_total_bl: float | None
    a_percent: float | None
    b_percent: float | None
    reconciliation_residual_bl: float | None
    attribution_status: str
    a_to_b: RadialCoverage
    b_to_a: RadialCoverage


def cumulative_contributions(
    samples: Sequence[ComparisonSample], intervals: Sequence[ComparisonInterval]
) -> list[CumulativeContribution]:
    """Track the available signed distance contributions from the window start.

    :param samples: Recorded comparison samples, including unavailable geometry.
    :param intervals: Attribution rows between successive samples.
    :return: Cumulative rows at sample times, with complete totals only as earned.
    """
    initial = samples[0]
    start = initial.separation_bl
    origin = 0.0 if intervals and start is not None else None
    rows = [
        CumulativeContribution(
            initial.time_s,
            0,
            0,
            0.0,
            0.0,
            origin,
            origin,
            origin,
            0.0 if start is not None else None,
            initial.trajectory_segment,
            "origin"
            if origin is not None
            else ("unavailable origin" if intervals else "no intervals"),
        )
    ]
    a_subtotal = b_subtotal = 0.0
    covered = 0
    for count, (sample, interval) in enumerate(
        zip(samples[1:], intervals, strict=True), 1
    ):
        if interval.a_change_bl is not None and interval.b_change_bl is not None:
            a_subtotal += interval.a_change_bl
            b_subtotal += interval.b_change_bl
            covered += 1

        complete = covered == count
        end = sample.separation_bl
        rows.append(
            CumulativeContribution(
                sample.time_s,
                count,
                covered,
                a_subtotal,
                b_subtotal,
                a_subtotal if complete else None,
                b_subtotal if complete else None,
                a_subtotal + b_subtotal if complete else None,
                end - start if end is not None and start is not None else None,
                sample.trajectory_segment,
                "complete" if complete else "incomplete",
            )
        )

    return rows


def distance_extreme(
    observations: Sequence[tuple[float, float | None]], *, maximum: bool
) -> Extreme | None:
    """Find a sampled distance extreme, including ties within distance precision.

    :param observations: Recorded times in seconds and distances in BL.
    :param maximum: Find the maximum when true, otherwise the minimum.
    :return: Extreme over available observations, or None.
    """
    available = [(time, value) for time, value in observations if value is not None]
    if not available:
        return None

    extreme = (max if maximum else min)(value for _, value in available)
    return Extreme(
        extreme,
        [
            time
            for time, value in available
            if isclose(value, extreme, rel_tol=0, abs_tol=POSITION_TOLERANCE_BL)
        ],
    )


def _radial_coverage(
    observations: Sequence[tuple[float, float | None, str]],
) -> RadialCoverage:
    """Summarise the directional potential-neighbour guarantee.

    :param observations: Sample time, upper bound in BL and directional status.
    :return: Bound maximum and coverage of the radial guarantee.
    """
    guaranteed = sum(status == "guaranteed" for _, _, status in observations)
    inconclusive = sum(status == "inconclusive" for _, _, status in observations)
    assessed = guaranteed + inconclusive
    unavailable = len(observations) - assessed
    status = (
        "incomplete coverage"
        if unavailable
        else ("inconclusive" if inconclusive else "guaranteed at every sample")
    )
    return RadialCoverage(
        distance_extreme(
            [(time, bound) for time, bound, _ in observations], maximum=True
        ),
        assessed,
        guaranteed,
        inconclusive,
        unavailable,
        status,
    )


def summarise_period(
    samples: Sequence[ComparisonSample], intervals: Sequence[ComparisonInterval]
) -> PeriodSummary:
    """Accumulate signed distances and independently verify endpoint change.

    :param samples: Recorded samples within the actual period boundaries.
    :param intervals: Interval measurements wholly inside the period.
    :return: Signed totals and shares if complete, with coverage and bound summaries.
    :raises ValueError: The attributed total fails to reconcile with the endpoints.
    """
    attributed = [
        row
        for row in intervals
        if row.a_change_bl is not None and row.b_change_bl is not None
    ]
    a_subtotal = fsum(row.a_change_bl for row in attributed)
    b_subtotal = fsum(row.b_change_bl for row in attributed)
    first, last = samples[0], samples[-1]
    start, end = first.separation_bl, last.separation_bl
    observed = end - start if start is not None and end is not None else None
    complete = bool(intervals) and len(attributed) == len(intervals)
    residual = a_percent = b_percent = None
    attribution_status = "no intervals" if not intervals else "incomplete"
    if complete:
        assert observed is not None
        net = fsum((a_subtotal, b_subtotal))
        if not isclose(
            net,
            observed,
            abs_tol=DISTANCE_RECONCILIATION_BL,
            rel_tol=RECONCILIATION_RELATIVE_TOLERANCE,
        ):
            raise ValueError(
                f"Separation changes failed to reconcile over "
                f"{first.time_s:g}–{last.time_s:g} s."
            )

        residual = net - observed
        attribution_status = "complete"
        if abs(net) > DISTANCE_RECONCILIATION_BL:
            a_percent = 100 * a_subtotal / net
            b_percent = 100 * b_subtotal / net

    return PeriodSummary(
        first.time_s,
        last.time_s,
        len(samples),
        len(intervals),
        len(attributed),
        fsum(row.duration_s for row in attributed),
        start,
        end,
        observed,
        a_subtotal,
        b_subtotal,
        a_subtotal if complete else None,
        b_subtotal if complete else None,
        a_percent,
        b_percent,
        residual,
        attribution_status,
        _radial_coverage(
            [(row.time_s, row.a_to_b_bound_bl, row.a_to_b_status) for row in samples]
        ),
        _radial_coverage(
            [(row.time_s, row.b_to_a_bound_bl, row.b_to_a_status) for row in samples]
        ),
    )
