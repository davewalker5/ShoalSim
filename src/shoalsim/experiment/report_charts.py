"""Render standalone SVG overlays of measured experiment trajectories."""

from html import escape
from itertools import groupby
from textwrap import indent, wrap

from shoalsim.experiment.models import MeasurementSeries

# Coordinates use a viewBox so the same plot can fit a narrow or wide screen.
PLOT_LEFT = 65
PLOT_TOP = 14
PLOT_WIDTH = 710
PLOT_HEIGHT = 210
TICK_INTERVALS = 5


def _trace(
    run_id: str,
    series: MeasurementSeries,
    colour: str,
    origin: tuple[float, float],
    scale: tuple[float, float],
) -> str:
    """Draw observed values and leave gaps where the measurement is unavailable.

    :param run_id: Run identifier for the SVG trace title.
    :param series: Source values in simulated seconds and their original units.
    :param colour: Stroke and point colour shared with the legend.
    :param origin: Time and measured value at the lower-left plot corner.
    :param scale: Pixels per second and pixels per measurement unit.
    :return: SVG markup for the observed segments.
    """
    marks = [
        f'<g stroke="{colour}" fill="{colour}">',
        f"  <title>Run {escape(run_id)}</title>",
    ]
    samples = zip(series.times, series.values, strict=True)

    # Joining across a blank cell would imply that the metric was measured
    # continuously through an interval where it was actually unavailable.
    for available, segment in groupby(
        samples, key=lambda sample: sample[1] is not None
    ):
        if not available:
            continue

        points = [
            (
                PLOT_LEFT + (time - origin[0]) * scale[0],
                PLOT_TOP + PLOT_HEIGHT - (value - origin[1]) * scale[1],
            )
            for time, value in segment
            if value is not None
        ]
        if len(points) == 1:
            x, y = points[0]
            marks.append(f'  <circle cx="{x:.2f}" cy="{y:.2f}" r="2.5"/>')
        else:
            coordinates = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
            # SVG point lists accept whitespace between coordinate pairs.
            wrapped = "\n".join(wrap(coordinates, width=88, break_long_words=False))
            marks.append(
                f'  <polyline fill="none" points="\n{indent(wrapped, "    ")}\n  "/>'
            )

    marks.append("</g>")
    return "\n".join(marks)


def render_overlay(
    traces: tuple[tuple[str, MeasurementSeries], ...],
    threshold: float,
    references: tuple[tuple[str, float], ...] = (),
) -> str:
    """Overlay full recorded trajectories on a shared simulation-time axis.

    :param traces: Ordered run IDs and series for the same measurement basis.
    :param threshold: Post-settling boundary in simulated seconds.
    :param references: Named horizontal thresholds in measurement units.
    :return: Accessible inline SVG with an HTML legend.
    """
    visible = tuple(
        (run_id, series)
        for run_id, series in traces
        if any(value is not None for value in series.values)
    )
    if not visible:
        return "<p>No observations to plot.</p>"

    earliest = min(series.times[0] for _, series in traces)
    latest = max(series.times[-1] for _, series in traces)
    values = (
        value for _, series in visible for value in series.values if value is not None
    )
    metric = visible[0][1].measurement

    # Include zero as a common reference. Starting unitless axes at the same
    # zero and one makes the order metrics comparable across their three bases.
    low, high = 0.0, 1.0 if metric.unit == "unitless" else 0.0
    for value in values:
        low, high = min(low, value), max(high, value)

    time_span = latest - earliest or 1.0
    value_span = high - low or 1.0
    origin = (earliest, low)
    scale = (PLOT_WIDTH / time_span, PLOT_HEIGHT / value_span)
    bottom = PLOT_TOP + PLOT_HEIGHT
    right = PLOT_LEFT + PLOT_WIDTH
    label = escape(f"{metric.basis} {metric.label} ({metric.unit})")
    opening = (
        '<svg viewBox="0 0 790 278" role="img" '
        f'aria-label="{label} by simulation time">'
    )
    elements = [
        f'<text x="{PLOT_LEFT}" y="{bottom + 43}">Simulation time (s)</text>',
        f'<text x="4" y="{PLOT_TOP + 3}">{escape(metric.unit)}</text>',
    ]
    for tick in range(TICK_INTERVALS + 1):
        fraction = tick / TICK_INTERVALS
        x = PLOT_LEFT + fraction * PLOT_WIDTH
        y = bottom - fraction * PLOT_HEIGHT
        elements.extend(
            (
                f'<path d="M{PLOT_LEFT},{y:.2f} H{right}" class="grid"/>',
                f'<text x="{PLOT_LEFT - 6}" y="{y + 4:.2f}" text-anchor="end">'
                f"{low + fraction * value_span:.4g}</text>",
                f'<text x="{x:.2f}" y="{bottom + 20}" text-anchor="middle">'
                f"{earliest + fraction * time_span:.5g}</text>",
            )
        )

    settling_legend = ""
    if earliest <= threshold <= latest:
        x = PLOT_LEFT + (threshold - earliest) * scale[0]
        elements.append(f'<path d="M{x:.2f},{PLOT_TOP} V{bottom}" class="settling"/>')
        settling_legend = f"<li>Dashed line: settling boundary ({threshold:g} s)</li>"

    legend = []
    for name, value in references:
        y = bottom - (value - low) * scale[1]
        elements.append(
            f'<path d="M{PLOT_LEFT},{y:.2f} H{right}" class="milestone-threshold"/>'
        )
        legend.append(f"<li>{escape(name)} threshold {value:g}</li>")

    for index, (run_id, series) in enumerate(visible):
        # Adjacent run IDs should have contrasting hues in the overlay.
        hue = (index * 137.508 + 220) % 360
        colour = f"hsl({hue:.1f} 72% 36%)"
        escaped_run = escape(run_id)
        elements.append(_trace(run_id, series, colour, origin, scale))
        legend.append(
            f'<li><span style="color:{colour}" aria-hidden="true">━</span> '
            f"Run {escaped_run}</li>"
        )

    if settling_legend:
        legend.append(settling_legend)

    return (
        opening
        + "\n"
        + indent("\n".join(elements), "  ")
        + '\n</svg>\n<ul class="legend">\n'
        + indent("\n".join(legend), "  ")
        + "\n</ul>"
    )
