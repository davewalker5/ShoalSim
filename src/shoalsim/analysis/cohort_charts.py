"""Render cohort measurements as standalone, dependency-free SVG charts."""

from collections.abc import Sequence
from dataclasses import dataclass
from html import escape
from itertools import groupby

from shoalsim.analysis.cohort import CohortSample
from shoalsim.analysis.cohort_movement import CourseChange, MovementInterval
from shoalsim.analysis.run_analysis import METRICS

_WIDTH = 790
_LEFT = 75
_PLOT_WIDTH = 680
_SPATIAL_PLOT_WIDTH = 440
_PLOT_HEIGHT = 146
_PANEL_HEIGHT = 222
_TICKS = 5
_MIN_CONNECTOR_LABEL_SPAN = 30


@dataclass(frozen=True)
class ChartPoint:
    """A recorded or derived observation in chart units."""

    x: float | None
    y: float | None
    segment: int | None = 1
    label: str = ""
    membership_change: bool = False


@dataclass(frozen=True)
class ChartSeries:
    """A labelled trace with a stable visual identity."""

    label: str
    colour: str
    points: Sequence[ChartPoint]
    dashed: bool = False


@dataclass(frozen=True)
class ChartPanel:
    """Plot traces on shared axes with optional references and connectors."""

    label: str
    x_label: str
    points: Sequence[ChartPoint]
    references: tuple[float, ...] = ()
    equal_spatial_scale: bool = False
    additional_series: Sequence[ChartSeries] = ()
    primary_label: str = ""
    primary_colour: str = "#126a82"
    reference_label: str = ""
    connectors: Sequence[tuple[ChartPoint, ChartPoint, str]] = ()
    y_ticks: tuple[float, ...] = ()


def _bounds(values: Sequence[float]) -> tuple[float, float]:
    """Provide padded display bounds in series units, even for a constant trace.

    :param values: Available measured and reference values.
    :return: Lower and upper axis limits.
    """
    if not values:
        return 0, 1

    low, high = min(values), max(values)
    pad = (high - low) * 0.07 if high > low else max(abs(low) * 0.07, 0.001)
    return low - pad, high + pad


def _render_panel(
    panel: ChartPanel,
    top: int,
    time_bounds: tuple[float, float] | None,
    time_ticks: Sequence[float] = (),
) -> list[str]:
    """Map measured series to labelled axes and disjoint SVG traces.

    :param panel: Observations and their display labels.
    :param top: Pixel coordinate of the upper plot border.
    :param time_bounds: Shared time limits, or None for the spatial chart.
    :param time_ticks: Recorded times to mark on a shared temporal axis.
    :return: SVG markup for the panel.
    """
    series = (
        ChartSeries(panel.primary_label, panel.primary_colour, panel.points),
        *panel.additional_series,
    )
    all_points = [point for trace in series for point in trace.points]
    x_min, x_max = time_bounds or _bounds(
        [point.x for point in all_points if point.x is not None]
    )
    y_min, y_max = _bounds(
        [point.y for point in all_points if point.y is not None]
        + list(panel.references)
    )
    if panel.y_ticks:
        y_min, y_max = panel.y_ticks[0], panel.y_ticks[-1]

    width = _PLOT_WIDTH
    if panel.equal_spatial_scale:
        width = _SPATIAL_PLOT_WIDTH
        # Use the same pixels per body length in x and y so the chart
        # preserves the shape of the trajectory and the direction of motion.
        span = max((x_max - x_min) / width, (y_max - y_min) / _PLOT_HEIGHT)
        x_middle, y_middle = (x_min + x_max) / 2, (y_min + y_max) / 2
        x_min, x_max = x_middle - span * width / 2, x_middle + span * width / 2
        y_min = y_middle - span * _PLOT_HEIGHT / 2
        y_max = y_middle + span * _PLOT_HEIGHT / 2

    bottom, right = top + _PLOT_HEIGHT, _LEFT + width
    x_scale = width / (x_max - x_min)
    y_scale = _PLOT_HEIGHT / (y_max - y_min)
    elements = [
        f'<text class="label" x="{_LEFT}" y="{top - 10}">{escape(panel.label)}</text>',
        f'<text x="{right}" y="{bottom + 39}" text-anchor="end">'
        f"{escape(panel.x_label)}</text>",
        f'<path class="axes" d="M{_LEFT} {top} V{bottom} H{right}"/>',
    ]
    x_ticks = time_ticks or [
        x_min + (x_max - x_min) * tick / _TICKS for tick in range(_TICKS + 1)
    ]
    for tick in x_ticks:
        x = _LEFT + (tick - x_min) * x_scale
        elements.append(
            f'<text x="{x:.3f}" y="{bottom + 18}" text-anchor="middle">'
            f"{tick:.6g}</text>"
        )

    y_ticks = panel.y_ticks or tuple(
        y_min + (y_max - y_min) * tick / _TICKS for tick in range(_TICKS + 1)
    )
    for tick in y_ticks:
        y = bottom - (tick - y_min) * y_scale
        elements.extend(
            (
                f'<path class="grid" d="M{_LEFT} {y:.3f} H{right}"/>',
                f'<text x="{_LEFT - 7}" y="{y + 4:.3f}" text-anchor="end">'
                f"{tick:.6g}</text>",
            )
        )

    reference_label = panel.reference_label or "Configured individual steering limit"
    for reference in panel.references:
        y = bottom - (reference - y_min) * y_scale
        elements.append(
            f'<path class="reference" d="M{_LEFT} {y:.3f} H{right}">'
            f"<title>{escape(reference_label)} ({reference:g})</title></path>"
        )

    if panel.references and not panel.additional_series:
        elements.append(
            f'<text x="{_LEFT}" y="{bottom + 39}">'
            f"Dashed: {escape(reference_label)}</text>"
        )

    if any(point.membership_change for point in all_points):
        elements.append(
            f'<text x="{_LEFT}" y="{bottom + 39}">'
            "Ring: first sample with a changed group assignment</text>"
        )

    for first, second, label in panel.connectors:
        x1 = _LEFT + (first.x - x_min) * x_scale
        y1 = bottom - (first.y - y_min) * y_scale
        x2 = _LEFT + (second.x - x_min) * x_scale
        y2 = bottom - (second.y - y_min) * y_scale
        elements.append(
            f'<path class="connector" d="M{x1:.3f} {y1:.3f} L{x2:.3f} {y2:.3f}">'
            f"<title>{escape(first.label)} ↔ {escape(second.label)}</title></path>"
        )
        if abs(x2 - x1) > _MIN_CONNECTOR_LABEL_SPAN:
            elements.append(
                f'<text class="annotation" x="{(x1 + x2) / 2:.3f}" '
                f'y="{(y1 + y2) / 2 - 4:.3f}" text-anchor="middle">'
                f"{escape(label)}</text>"
            )

    has_points = False
    for trace in series:
        dash = ' stroke-dasharray="4 4"' if trace.dashed else ""
        for segment, points in groupby(
            trace.points,
            key=lambda point: (
                point.segment if point.x is not None and point.y is not None else None
            ),
        ):
            if segment is None:
                continue

            marks = [
                (
                    _LEFT + (point.x - x_min) * x_scale,
                    bottom - (point.y - y_min) * y_scale,
                    point,
                )
                for point in points
                if point.x is not None and point.y is not None
            ]
            if not marks:
                continue

            has_points = True
            if len(marks) > 1:
                coordinates = " ".join(f"{x:.3f},{y:.3f}" for x, y, _ in marks)
                elements.append(
                    f'<polyline class="trace" style="stroke:{trace.colour}" '
                    f'points="{coordinates}"{dash}/>'
                )

            for x, y, point in marks:
                if point.membership_change:
                    elements.append(
                        f'<circle class="change" cx="{x:.3f}" cy="{y:.3f}" r="5"/>'
                    )

                label = f"<title>{escape(point.label)}</title>" if point.label else ""
                marker = (
                    f"fill:white;stroke:{trace.colour}"
                    if trace.dashed
                    else f"fill:{trace.colour}"
                )
                elements.append(
                    f'<circle style="{marker}" cx="{x:.3f}" '
                    f'cy="{y:.3f}" r="2.5">{label}</circle>'
                )

    if panel.primary_label:
        for index, trace in enumerate(series):
            x = _LEFT + 132 * index
            y = bottom + 57
            dash = ' stroke-dasharray="4 4"' if trace.dashed else ""
            elements.append(
                f'<path d="M{x} {y - 4} h16" stroke="{trace.colour}" '
                f'stroke-width="2"{dash}/>'
                f'<text x="{x + 22}" y="{y}">{escape(trace.label)}</text>'
            )

        if panel.references and panel.additional_series and panel.reference_label:
            x = _LEFT + 132 * len(series)
            elements.append(
                f'<text x="{x}" y="{bottom + 57}">'
                f"Dashed: {escape(reference_label)}</text>"
            )

    if not has_points:
        elements.append(
            f'<text x="{_LEFT + 16}" y="{top + 22}">No available observations</text>'
        )

    return elements


def render_svg(
    title: str,
    panels: Sequence[ChartPanel],
    times: Sequence[float] = (),
    *,
    subtitle: str = "",
    recorded_ticks: bool = False,
) -> bytes:
    """Assemble a standalone chart with consistent presentation across panels.

    :param title: Chart title.
    :param panels: Panels in display order.
    :param times: Recorded window for charts with a shared time axis.
    :param subtitle: Optional cohort identities accompanying the chart title.
    :param recorded_ticks: Label the temporal axis with selected recorded times.
    :return: UTF-8 SVG.
    """
    header_offset = 20 if subtitle else 0
    height = 56 + header_offset + len(panels) * _PANEL_HEIGHT
    width = _WIDTH if times else _LEFT + _SPATIAL_PLOT_WIDTH + 40
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'role="img" aria-label="{escape(f"{title} {subtitle}".strip(), quote=True)}">',
        f"<title>{escape(title)}</title>",
        '<rect width="100%" height="100%" fill="white"/>',
        "<style>",
        "text{fill:#172c37;font:12px system-ui,sans-serif}",
        ".heading{font-size:20px;font-weight:bold}.label{font-weight:bold}",
        ".grid{stroke:#e1e8eb}.axes{stroke:#80939c;fill:none}",
        ".trace{stroke:#126a82;stroke-width:1.7;fill:none}",
        ".reference{stroke:#9b461e;stroke-dasharray:5 4}circle{fill:#126a82}",
        ".change{fill:white;stroke:#9b461e;stroke-width:1.5}",
        ".connector{fill:none;stroke:#80939c;stroke-dasharray:3 3}",
        ".annotation{fill:#435b65;font-size:10px}",
        "</style>",
        f'<text class="heading" x="{_LEFT}" y="31">{escape(title)}</text>',
    ]
    if subtitle:
        elements.append(f'<text x="{_LEFT}" y="51">{escape(subtitle)}</text>')

    bounds = _bounds(times) if times else None
    time_ticks = []
    if recorded_ticks and times:
        stride = max(1, (len(times) - 1 + _TICKS - 1) // _TICKS)
        time_ticks = list(times[::stride])
        if times[-1] != time_ticks[-1]:
            time_ticks.append(times[-1])

    for index, panel in enumerate(panels):
        elements.extend(
            _render_panel(
                panel, 70 + header_offset + index * _PANEL_HEIGHT, bounds, time_ticks
            )
        )

    return ("\n".join([*elements, "</svg>"]) + "\n").encode("utf-8")


def render_cohort_charts(
    samples: Sequence[CohortSample],
    intervals: Sequence[MovementInterval],
    turns: Sequence[CourseChange],
    turn_limit: float,
) -> dict[str, bytes]:
    """Plot the same observations and model reference exported to CSV and JSON.

    :param samples: Spatial and behavioural sample results.
    :param intervals: Motion and course observations at interval midpoints.
    :param turns: Turning estimates timestamped between course midpoints.
    :param turn_limit: Configured individual steering limit in degrees per second.
    :return: SVG contents keyed by the output suffix before the extension.
    """
    time_label = "Simulation time (s)"
    times = [sample.time for sample in samples]
    organisation = []
    for metric in METRICS:
        if metric.field == "close_encounters":
            continue

        points = []
        for sample in samples:
            value = getattr(sample.metrics, metric.field)
            points.append(
                ChartPoint(sample.time, value, 1 if value is not None else None)
            )

        organisation.append(
            ChartPanel(f"{metric.label} ({metric.unit})", time_label, points)
        )

    trajectory = []
    previous_assignments = None
    for sample in samples:
        groups = ", ".join(
            f"{label}: {count}"
            for label, count in sorted((sample.groups or {}).items())
        )
        label = f"{sample.time:g} s" + (f" | {groups}" if groups else "")
        changed = (
            previous_assignments is not None
            and sample.assignments != previous_assignments
        )
        trajectory.append(
            ChartPoint(*sample.centre, sample.trajectory_segment, label, changed)
        )
        previous_assignments = sample.assignments

    course = [
        ChartPoint(row.midpoint_s, row.unwrapped_course_deg, row.course_segment)
        for row in intervals
    ]
    rates = [
        ChartPoint(
            row.midpoint_s,
            row.rate_deg_per_s,
            1 if row.rate_deg_per_s is not None else None,
        )
        for row in turns
    ]
    charts = {
        "organisation": render_svg("Cohort organisation", organisation, times),
        "trajectory": render_svg(
            "Centroid trajectory",
            [
                ChartPanel(
                    "Centroid y (BL)",
                    "Centroid x (BL)",
                    trajectory,
                    equal_spatial_scale=True,
                )
            ],
        ),
        "course": render_svg(
            "Centroid course and turning",
            [
                ChartPanel("Unwrapped course (°)", time_label, course),
                ChartPanel(
                    "Course-change rate (°/s)",
                    time_label,
                    rates,
                    (-turn_limit, turn_limit) if turn_limit else (0.0,),
                ),
            ],
            times,
        ),
    }
    if samples[0].pair_heading_difference_deg is not None:
        charts["pair"] = render_svg(
            "Two-fish cohesion",
            [
                ChartPanel(
                    "Separation (BL)",
                    time_label,
                    [
                        ChartPoint(sample.time, sample.pair_separation_bl)
                        for sample in samples
                    ],
                ),
                ChartPanel(
                    "Heading difference (°)",
                    time_label,
                    [
                        ChartPoint(sample.time, sample.pair_heading_difference_deg)
                        for sample in samples
                    ],
                ),
            ],
            times,
        )

    return charts
