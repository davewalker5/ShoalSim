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


@dataclass(frozen=True)
class _Point:
    """A recorded or derived observation in chart units."""

    x: float | None
    y: float | None
    segment: int | None = 1
    label: str = ""
    membership_change: bool = False


@dataclass(frozen=True)
class _Panel:
    """A single series and its axis labels and optional reference lines."""

    label: str
    x_label: str
    points: Sequence[_Point]
    references: tuple[float, ...] = ()
    equal_spatial_scale: bool = False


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
    panel: _Panel, top: int, time_bounds: tuple[float, float] | None
) -> list[str]:
    """Map one measured series to labelled axes and disjoint SVG traces.

    :param panel: Observations and their display labels.
    :param top: Pixel coordinate of the upper plot border.
    :param time_bounds: Shared time limits, or None for the spatial chart.
    :return: SVG markup for the panel.
    """
    x_min, x_max = time_bounds or _bounds(
        [point.x for point in panel.points if point.x is not None]
    )
    y_min, y_max = _bounds(
        [point.y for point in panel.points if point.y is not None]
        + list(panel.references)
    )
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
    for tick in range(_TICKS + 1):
        portion = tick / _TICKS
        x = _LEFT + width * portion
        y = bottom - _PLOT_HEIGHT * portion
        elements.extend(
            (
                f'<path class="grid" d="M{_LEFT} {y:.3f} H{right}"/>',
                f'<text x="{_LEFT - 7}" y="{y + 4:.3f}" text-anchor="end">'
                f"{y_min + (y_max - y_min) * portion:.6g}</text>",
                f'<text x="{x:.3f}" y="{bottom + 18}" text-anchor="middle">'
                f"{x_min + (x_max - x_min) * portion:.6g}</text>",
            )
        )

    for reference in panel.references:
        y = bottom - (reference - y_min) * y_scale
        elements.append(
            f'<path class="reference" d="M{_LEFT} {y:.3f} H{right}">'
            f"<title>Individual steering limit: {reference:+g} °/s</title></path>"
        )

    if panel.references:
        elements.append(
            f'<text x="{_LEFT}" y="{bottom + 39}">'
            "Dashed lines: configured individual steering limit</text>"
        )

    if any(point.membership_change for point in panel.points):
        elements.append(
            f'<text x="{_LEFT}" y="{bottom + 39}">'
            "Ring: first sample with a changed group assignment</text>"
        )

    has_points = False
    for segment, points in groupby(
        panel.points,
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
            elements.append(f'<polyline class="trace" points="{coordinates}"/>')

        for x, y, point in marks:
            if point.membership_change:
                elements.append(
                    f'<circle class="change" cx="{x:.3f}" cy="{y:.3f}" r="5"/>'
                )

            label = f"<title>{escape(point.label)}</title>" if point.label else ""
            elements.append(
                f'<circle cx="{x:.3f}" cy="{y:.3f}" r="2.5">{label}</circle>'
            )

    if not has_points:
        elements.append(
            f'<text x="{_LEFT + 16}" y="{top + 22}">No available observations</text>'
        )

    return elements


def _svg(title: str, panels: Sequence[_Panel], times: Sequence[float] = ()) -> bytes:
    """Assemble a standalone chart with consistent presentation across panels.

    :param title: Chart title.
    :param panels: Panels in display order.
    :param times: Recorded window for charts with a shared time axis.
    :return: UTF-8 SVG.
    """
    height = 56 + len(panels) * _PANEL_HEIGHT
    width = _WIDTH if times else _LEFT + _SPATIAL_PLOT_WIDTH + 40
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'role="img" aria-label="{escape(title, quote=True)}">',
        f"<title>{escape(title)}</title>",
        '<rect width="100%" height="100%" fill="white"/>',
        "<style>",
        "text{fill:#172c37;font:12px system-ui,sans-serif}",
        ".heading{font-size:20px;font-weight:bold}.label{font-weight:bold}",
        ".grid{stroke:#e1e8eb}.axes{stroke:#80939c;fill:none}",
        ".trace{stroke:#126a82;stroke-width:1.7;fill:none}",
        ".reference{stroke:#9b461e;stroke-dasharray:5 4}circle{fill:#126a82}",
        ".change{fill:white;stroke:#9b461e;stroke-width:1.5}",
        "</style>",
        f'<text class="heading" x="{_LEFT}" y="31">{escape(title)}</text>',
    ]
    bounds = _bounds(times) if times else None
    for index, panel in enumerate(panels):
        elements.extend(_render_panel(panel, 70 + index * _PANEL_HEIGHT, bounds))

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
            points.append(_Point(sample.time, value, 1 if value is not None else None))

        organisation.append(
            _Panel(f"{metric.label} ({metric.unit})", time_label, points)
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
            _Point(*sample.centre, sample.trajectory_segment, label, changed)
        )
        previous_assignments = sample.assignments

    course = [
        _Point(row.midpoint_s, row.unwrapped_course_deg, row.course_segment)
        for row in intervals
    ]
    rates = [
        _Point(
            row.midpoint_s,
            row.rate_deg_per_s,
            1 if row.rate_deg_per_s is not None else None,
        )
        for row in turns
    ]
    charts = {
        "organisation": _svg("Cohort organisation", organisation, times),
        "trajectory": _svg(
            "Centroid trajectory",
            [
                _Panel(
                    "Centroid y (BL)",
                    "Centroid x (BL)",
                    trajectory,
                    equal_spatial_scale=True,
                )
            ],
        ),
        "course": _svg(
            "Centroid course and turning",
            [
                _Panel("Unwrapped course (°)", time_label, course),
                _Panel(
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
        charts["pair"] = _svg(
            "Two-fish cohesion",
            [
                _Panel(
                    "Separation (BL)",
                    time_label,
                    [
                        _Point(sample.time, sample.pair_separation_bl)
                        for sample in samples
                    ],
                ),
                _Panel(
                    "Heading difference (°)",
                    time_label,
                    [
                        _Point(sample.time, sample.pair_heading_difference_deg)
                        for sample in samples
                    ],
                ),
            ],
            times,
        )

    return charts
