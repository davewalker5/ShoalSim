"""Render the exported cohort comparison observations as standalone SVG charts."""

from collections.abc import Sequence
from dataclasses import dataclass, replace

from shoalsim.analysis.cohort import CohortSample
from shoalsim.analysis.cohort_charts import (
    ChartPanel,
    ChartPoint,
    ChartSeries,
    render_svg,
)
from shoalsim.analysis.cohort_comparison import Comparison
from shoalsim.analysis.cohort_comparison_summary import CumulativeContribution
from shoalsim.analysis.run_analysis import METRICS

_A_COLOUR = "#126a82"
_B_COLOUR = "#ae4e30"
_NET_COLOUR = "#45496b"
_OBSERVED_COLOUR = "#3e774c"
_TIME_LABEL = "Simulation time (s)"
CHART_NAMES = (
    "organisation",
    "trajectory",
    "separation",
    "accumulation",
    "direction",
    "interaction",
)


@dataclass(frozen=True)
class ComparisonLabels:
    """Descriptive names associated with the permanent A and B chart identities."""

    a: str
    b: str


def _pair_panel(
    label: str,
    times: Sequence[float],
    a: Sequence[float | None],
    b: Sequence[float | None],
    *,
    references: tuple[float, ...] = (),
    reference_label: str = "",
    extra_series: Sequence[ChartSeries] = (),
    a_label: str = "A",
    b_label: str = "B",
    segments: Sequence[int | None] | None = None,
) -> ChartPanel:
    """Prepare two aligned time series and any associated comparison traces.

    :param label: Measure and unit displayed above the axis.
    :param times: Recorded times or interval midpoints in seconds.
    :param a: Exported values associated with cohort A.
    :param b: Exported values associated with cohort B.
    :param references: Horizontal reference levels.
    :param reference_label: Meaning of any contextual reference lines.
    :param extra_series: Other already calculated values on the same axes.
    :param a_label: Short legend label for the first trace.
    :param b_label: Short legend label for the second trace.
    :param segments: Shared trajectory segments when displaying sample geometry.
    :return: Panel which displays unavailable observations as gaps.
    """
    segment_ids = segments if segments is not None else [1] * len(times)
    return ChartPanel(
        label,
        _TIME_LABEL,
        [
            ChartPoint(time, value, segment)
            for time, value, segment in zip(times, a, segment_ids, strict=True)
        ],
        references,
        additional_series=(
            ChartSeries(
                b_label,
                _B_COLOUR,
                [
                    ChartPoint(time, value, segment)
                    for time, value, segment in zip(times, b, segment_ids, strict=True)
                ],
            ),
            *extra_series,
        ),
        primary_label=a_label,
        primary_colour=_A_COLOUR,
        reference_label=reference_label,
    )


def _trajectory(comparison: Comparison, labels: ComparisonLabels) -> ChartPanel:
    """Plot shared positions with connectors between simultaneous observations.

    :param comparison: Shared samples and individual group assignments.
    :param labels: Descriptive cohort names used for point labels.
    :return: Equal-scale view of both centroid trajectories and segment breaks.
    """

    def points(
        centroid_x: Sequence[float | None],
        centroid_y: Sequence[float | None],
        cohort: Sequence[CohortSample],
        label: str,
    ) -> list[ChartPoint]:
        """Label shared centroids and mark changes in observed group assignments.

        :param centroid_x: Shared-image horizontal positions in BL.
        :param centroid_y: Shared-image vertical positions in BL.
        :param cohort: Corresponding individual cohort observations.
        :param label: Descriptive name for this centroid.
        :return: Points flagged at the first observed sample with a group change.
        """
        result = []
        previous = None
        for x, y, sample, individual in zip(
            centroid_x, centroid_y, comparison.samples, cohort, strict=True
        ):
            result.append(
                ChartPoint(
                    x,
                    y,
                    sample.trajectory_segment,
                    f"{label} at {sample.time_s:g} s",
                    previous is not None and individual.assignments != previous,
                )
            )
            previous = individual.assignments

        return result

    samples = comparison.samples
    a = points(
        [row.a_x_bl for row in samples],
        [row.a_y_bl for row in samples],
        comparison.cohort_a,
        labels.a,
    )
    b = points(
        [row.b_x_bl for row in samples],
        [row.b_y_bl for row in samples],
        comparison.cohort_b,
        labels.b,
    )
    valid = [
        (first, second, f"{row.time_s:g} s")
        for first, second, row in zip(a, b, samples, strict=True)
        if first.x is not None
    ]
    connectors = []
    if valid:
        indices = sorted({0, len(valid) // 2, len(valid) - 1})
        connectors = [valid[index] for index in indices]

    return ChartPanel(
        "Centroid y (BL)",
        "Centroid x (BL)",
        a,
        equal_spatial_scale=True,
        additional_series=(ChartSeries("B", _B_COLOUR, b),),
        primary_label="A",
        primary_colour=_A_COLOUR,
        connectors=connectors,
    )


def render_comparison_charts(
    comparison: Comparison,
    cumulative: Sequence[CumulativeContribution],
    labels: ComparisonLabels,
    half_field_of_view: float,
) -> dict[str, bytes]:
    """Render the comparison charts directly from the exported measures.

    :param comparison: Aligned individual and shared comparison observations.
    :param cumulative: Signed distance contributions through recorded time.
    :param labels: Labels for cohorts A and B.
    :param half_field_of_view: Model half-angle in degrees, for context.
    :return: SVG contents keyed by comparison chart name.
    """
    samples, intervals = comparison.samples, comparison.intervals
    times = [sample.time_s for sample in samples]
    midpoints = [row.midpoint_s for row in intervals]
    identities = f"A · {labels.a}   /   B · {labels.b}"
    separation = [
        ChartPoint(row.time_s, row.separation_bl, row.trajectory_segment)
        for row in samples
    ]
    distance_panel = ChartPanel("Separation (BL)", _TIME_LABEL, separation)
    contributions = _pair_panel(
        "Separation rates (BL/s) · positive diverges, negative converges",
        midpoints,
        [row.a_rate_bl_per_s for row in intervals],
        [row.b_rate_bl_per_s for row in intervals],
        references=(0.0,),
        extra_series=(
            ChartSeries(
                "Net rate",
                _NET_COLOUR,
                [
                    ChartPoint(row.midpoint_s, row.separation_rate_bl_per_s)
                    for row in intervals
                ],
            ),
        ),
    )
    accumulation = _pair_panel(
        "Change from first sample (BL)",
        times,
        [row.a_total_bl for row in cumulative],
        [row.b_total_bl for row in cumulative],
        references=(0.0,),
        extra_series=(
            ChartSeries(
                "A + B",
                _NET_COLOUR,
                [ChartPoint(row.time_s, row.combined_total_bl) for row in cumulative],
            ),
            ChartSeries(
                "Observed change",
                _OBSERVED_COLOUR,
                [
                    ChartPoint(
                        row.time_s, row.observed_change_bl, row.trajectory_segment
                    )
                    for row in cumulative
                ],
                dashed=True,
            ),
        ),
    )
    angles = _pair_panel(
        "Angle towards the other centroid (°)",
        midpoints,
        [row.a_angle_deg for row in intervals],
        [row.b_angle_deg for row in intervals],
        references=(half_field_of_view,),
        reference_label=f"Model half field of view ({half_field_of_view:g}°)",
    )
    angles = replace(angles, y_ticks=(0, 90, 180))
    interaction = _pair_panel(
        "Directional upper bounds and separation (BL)",
        times,
        [row.a_to_b_bound_bl for row in samples],
        [row.b_to_a_bound_bl for row in samples],
        references=(samples[0].attraction_radius_bl,),
        reference_label="Outer attraction radius",
        extra_series=(ChartSeries("Separation", _NET_COLOUR, separation),),
        a_label="A → B bound",
        b_label="B → A bound",
        segments=[row.trajectory_segment for row in samples],
    )
    organisation = [
        _pair_panel(
            metric.heading,
            times,
            [getattr(row.metrics, metric.field) for row in comparison.cohort_a],
            [getattr(row.metrics, metric.field) for row in comparison.cohort_b],
        )
        for metric in METRICS
    ]
    panels = {
        "organisation": ("Cohort organisation", organisation),
        "trajectory": (
            "Shared centroid trajectories",
            [_trajectory(comparison, labels)],
        ),
        "separation": ("Separation and contributions", [distance_panel, contributions]),
        "accumulation": ("Accumulated contributions", [accumulation]),
        "direction": ("Relative direction of movement", [angles]),
        "interaction": ("Potential for behavioural interaction", [interaction]),
    }
    return {
        name: render_svg(
            title,
            chart_panels,
            () if name == "trajectory" else times,
            subtitle=identities,
            recorded_ticks=True,
        )
        for name, (title, chart_panels) in panels.items()
    }
