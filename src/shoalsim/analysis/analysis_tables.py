"""Share the analysis table layouts between the window and workbook."""

from collections.abc import Iterator
from dataclasses import astuple

from shoalsim.analysis.group_dynamics import (
    MOTION_HEADERS,
    NEIGHBOUR_HEADERS,
    DynamicsObservation,
    dynamics_cells,
)
from shoalsim.analysis.group_measurement import GROUP_GEOMETRY_HEADERS, GroupAnalysis
from shoalsim.analysis.run_analysis import METRICS, RunAnalysis, format_value
from shoalsim.analysis.structural_events import StructuralEvent, StructuralEventType
from shoalsim.model.configuration import MODEL_VERSION, NUMERIC_CONTROLS, Configuration
from shoalsim.model.settings_metadata import CHOICES, GROUPS, TOGGLES
from shoalsim.model.spatial import group_label

SUMMARY_HEADERS = (
    "Metric",
    "Valid",
    "Unavailable",
    "Minimum",
    "Maximum",
    "Mean",
    "Median",
    "SD",
)


GROUP_DETAIL_HEADERS = (
    "Group",
    *GROUP_GEOMETRY_HEADERS,
    "Fish",
    *MOTION_HEADERS,
    *NEIGHBOUR_HEADERS,
)


def group_detail_rows(
    analysis: GroupAnalysis, dynamics: DynamicsObservation
) -> Iterator[tuple[str | float | int | None, ...]]:
    """List geometry, group motion and neighbour readings in table order.

    :param analysis: Measurements of multi-fish groups in the current sample.
    :param dynamics: Motion and relationships for the same groups.
    :return: One row per group, preserving numeric and unavailable readings.
    """
    for group in analysis.groups:
        geometry = (
            astuple(group.geometry)
            if group.geometry is not None
            else (None,) * len(GROUP_GEOMETRY_HEADERS)
        )
        yield (
            group_label(group.display_id),
            *geometry,
            group.size,
            *dynamics_cells(dynamics.groups[group.component_id]),
        )


def summary_rows(
    analysis: RunAnalysis,
) -> Iterator[tuple[str | int | float | None, ...]]:
    """
    List statistics in metric order, with gaps for undefined statistics.

    :param analysis: Completed recording analysis.
    :return: Rows in the order of the summary table headings.
    """
    for metric, summary in zip(METRICS, analysis.summaries, strict=True):
        yield (
            metric.heading,
            summary.valid,
            summary.unavailable,
            summary.minimum,
            summary.maximum,
            summary.mean,
            summary.median,
            summary.standard_deviation,
        )


def settings_rows(config: Configuration) -> list[tuple[str, str | int | float]]:
    """
    List the applied settings using the simulation editor's names and order.

    :param config: Configuration saved with the recording.
    :return: Display names and applied setting values.
    """
    rows = []
    for _, names in GROUPS:
        for name in names:
            value = getattr(config, name)
            if name in TOGGLES:
                rows.append((TOGGLES[name], "On" if value else "Off"))
            elif name in CHOICES:
                rows.append((CHOICES[name][0], value.value))
            else:
                rows.append((NUMERIC_CONTROLS[name].label, value))

    return rows


def metadata_rows(analysis: RunAnalysis) -> tuple[tuple[str, str], ...]:
    """
    Describe the source recording, retained samples and metric settings.

    :param analysis: Completed recording analysis.
    :return: Labelled metadata in display order.
    """
    recording = analysis.recording
    config = recording.config
    coverage = (
        "Recording interrupted. Results cover the retained samples."
        if recording.interrupted
        else "Coverage ends at the last saved sample."
    )
    rotation = analysis.rotation.settings
    return (
        ("Filename", analysis.source.name),
        ("Checksum (SHA-256)", recording.source_checksum or "Unavailable"),
        ("Population (fish)", str(config.population)),
        ("Seed", str(config.seed)),
        ("Timestep (s)", format_value(config.time_step)),
        ("Sample interval (steps)", str(recording.interval)),
        (
            "Sample interval (s)",
            format_value(recording.interval * config.time_step),
        ),
        (
            "Recorded steps",
            f"{recording.samples[0].step}–{recording.samples[-1].step}",
        ),
        (
            "Recorded time (s)",
            f"{format_value(analysis.times[0])}–{format_value(analysis.times[-1])}",
        ),
        ("Samples", f"{len(recording.samples):,}"),
        ("Model version", str(MODEL_VERSION)),
        ("Recording schema version", str(analysis.recording.schema_version)),
        ("Metrics version", str(analysis.metric_version)),
        ("Encounter threshold (BL)", format_value(analysis.encounter_distance)),
        (
            "Rotational order establishment threshold",
            str(rotation.establishment_threshold),
        ),
        ("Rotational order loss threshold", str(rotation.loss_threshold)),
        (
            "Rotational order establishment persistence (s)",
            str(rotation.establishment_persistence),
        ),
        ("Rotational order loss persistence (s)", str(rotation.loss_persistence)),
        ("Coverage", coverage),
    )


EVENT_HEADERS = ("Time (s)", "Step", "Event Type", "Event description")
EventRow = tuple[float, int, str, str]


def event_rows(analysis: RunAnalysis) -> tuple[EventRow, ...]:
    """Combine structural and rotational transitions in simulation step order.

    :param analysis: Recording analysis with completed event detection.
    :return: Numeric onset time, step, event type and description for each event.
    """
    rows = [
        (event.timestamp, event.step, str(event.kind), event_description(event))
        for event in analysis.structural_events
    ]
    rows.extend(
        (
            event.timestamp,
            event.onset_step,
            str(event.kind),
            f"{group_label(event.group_id)}"
            f" · Confirmed at {format_value(event.confirmation_time)} s"
            f" (step {event.confirmation_step:,})",
        )
        for event in analysis.rotation.events
    )
    rows.sort(key=lambda row: row[1])
    return tuple(rows)


def event_description(event: StructuralEvent) -> str:
    """Summarise membership evidence and its confirmation status in one row.

    :param event: Detected sample-level transition.
    :return: Human-readable description for the timeline.
    """
    before = ", ".join(group_label(group.group_id) for group in event.before)
    after = ", ".join(group_label(group.group_id) for group in event.after)
    transition = f"{before} → {after}" if before and after else before or after
    if event.kind is StructuralEventType.DEPARTURE:
        transition = f"{before} → ungrouped"
    elif event.kind is StructuralEventType.ARRIVAL:
        transition = f"Ungrouped → {after}"

    initial = "Initial sample · " if event.previous_step is None else ""
    persisted = ""
    if event.persistent_fish_indices:
        persisted = f", {len(event.persistent_fish_indices)} persisted"

    return (
        f"{initial}{transition} · {len(event.fish_indices)} fish"
        f"{persisted} · {event.status}"
    )
