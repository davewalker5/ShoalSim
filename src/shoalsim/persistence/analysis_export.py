"""Export completed recording measurements and their provenance as a workbook."""

from collections.abc import Iterator
from dataclasses import astuple, replace
from enum import Flag, auto
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

from xlsxwriter import Workbook
from xlsxwriter.exceptions import XlsxWriterException
from xlsxwriter.format import Format
from xlsxwriter.worksheet import Worksheet

from shoalsim.analysis.analysis_tables import (
    EVENT_HEADERS,
    SUMMARY_HEADERS,
    event_description,
    metadata_rows,
    settings_rows,
    summary_rows,
)
from shoalsim.analysis.group_dynamics import (
    MINIMUM_HEADING_SPEED,
    MOTION_HEADERS,
    NEIGHBOUR_HEADERS,
    RELATIONSHIP_HEADERS,
    TRAVEL_DIRECTION_TOLERANCE,
    GroupObservation,
    dynamics_cells,
    measure_dynamics,
    relationship_cells,
)
from shoalsim.analysis.group_identity import GroupIdentityTracker
from shoalsim.analysis.group_measurement import GROUP_GEOMETRY_HEADERS, measure_groups
from shoalsim.analysis.run_analysis import METRICS, SAMPLE_HEADERS, RunAnalysis
from shoalsim.analysis.structural_events import StructuralEvent, StructuralEventDetector
from shoalsim.model.spatial import SpatialGroupSettings, group_label, identify_groups
from shoalsim.version import application_version

_MAX_SAMPLE_ROWS = 1_048_575  # Excel reserves one row for the column headings.
_SCHEMA_VERSION = 6
_SAMPLE_INDEX = "Sample index"
_SAMPLE_KEYS = (_SAMPLE_INDEX, *SAMPLE_HEADERS[:2])
_WEIGHTED_METRICS = tuple(
    metric for metric in METRICS if metric.field != "close_encounters"
)


class ExportDataset(Flag):
    """Analytical datasets that can be included in a workbook."""

    WHOLE_POPULATION = auto()
    GROUPS = auto()
    GROUP_AGGREGATES = auto()
    GROUP_RELATIONSHIPS = auto()
    EVENT_TIMELINE = auto()


DATASET_LABELS = (
    (ExportDataset.WHOLE_POPULATION, "Whole-population measurements"),
    (ExportDataset.GROUPS, "Individual group measurements"),
    (
        ExportDataset.GROUP_AGGREGATES,
        "Population structure and aggregate group measurements",
    ),
    (ExportDataset.GROUP_RELATIONSHIPS, "Pairwise group relationships"),
    (ExportDataset.EVENT_TIMELINE, "Event Timeline"),
)


def export_analysis(
    analysis: RunAnalysis,
    destination: Path,
    datasets: ExportDataset = ExportDataset.WHOLE_POPULATION,
    group_settings: SpatialGroupSettings = SpatialGroupSettings(),
) -> None:
    """
    Save the selected analysis datasets with their recording provenance.

    :param analysis: Completed analysis of a saved recording.
    :param destination: Path of the XLSX workbook to publish.
    :param datasets: Analytical datasets to include alongside recording context.
    :param group_settings: Connectivity threshold used for group-based datasets.
    :raises ValueError: The destination or recorded dataset cannot be exported.
    :raises OSError: The workbook could not be written.
    """
    if not datasets:
        raise ValueError("Select at least one analytical dataset to export.")

    if destination.suffix.lower() != ".xlsx":
        raise ValueError("Choose a filename ending in .xlsx.")

    if destination.resolve() == analysis.source.resolve() or (
        destination.exists()
        and analysis.source.exists()
        and destination.samefile(analysis.source)
    ):
        raise ValueError("Choose a destination other than the source recording.")

    if not analysis.recording.source_checksum:
        raise ValueError("The analysis has no source recording checksum.")

    if (
        datasets & (ExportDataset.WHOLE_POPULATION | ExportDataset.GROUP_AGGREGATES)
        and len(analysis.times) > _MAX_SAMPLE_ROWS
    ):
        raise ValueError("The recording has too many samples for one XLSX sheet.")

    # Publish only a complete workbook. Keeping the temporary workbook beside
    # the destination allows a failed export to preserve any previous file.
    with TemporaryDirectory(dir=destination.parent) as directory:
        temporary = Path(directory) / "analysis.xlsx"
        try:
            _write_workbook(analysis, temporary, datasets, group_settings)
        except XlsxWriterException as error:
            raise OSError(str(error)) from error

        temporary.replace(destination)


def _write_workbook(
    analysis: RunAnalysis,
    path: Path,
    datasets: ExportDataset,
    group_settings: SpatialGroupSettings,
) -> None:
    """
    Write selected analytical tables and the context required to interpret them.

    :param analysis: Completed analysis matching the displayed tables.
    :param path: Temporary workbook path.
    :param datasets: Analytical datasets selected for this export.
    :param group_settings: Connectivity threshold for the exported groups.
    :raises XlsxWriterException: The workbook could not be produced.
    """
    options = {
        "constant_memory": True,
        "use_zip64": True,
        "tmpdir": str(path.parent),
        "strings_to_formulas": False,
        "strings_to_urls": False,
    }
    with Workbook(path, options) as workbook:
        heading = workbook.add_format({"bold": True})
        if ExportDataset.WHOLE_POPULATION in datasets:
            _write_population(workbook, heading, analysis)

        if datasets & (
            ExportDataset.GROUPS
            | ExportDataset.GROUP_AGGREGATES
            | ExportDataset.GROUP_RELATIONSHIPS
        ):
            _write_group_datasets(workbook, heading, analysis, datasets, group_settings)

        if ExportDataset.EVENT_TIMELINE in datasets:
            _write_event_timeline(workbook, heading, analysis, group_settings)

        settings = workbook.add_worksheet("Settings")
        settings.set_column(0, 0, 30)
        settings.set_column(1, 1, 20)
        settings.write_row(0, 0, ("Setting", "Value"), heading)
        for row, cells in enumerate(settings_rows(analysis.recording.config), start=1):
            settings.write_row(row, 0, cells)

        metadata = workbook.add_worksheet("Metadata")
        metadata.set_column(0, 0, 31)
        metadata.set_column(1, 1, 72)
        metadata.write_row(0, 0, ("Field", "Value"), heading)
        recorded_context = (
            *metadata_rows(analysis),
            ("Export schema version", _SCHEMA_VERSION),
            (
                "Exported datasets",
                ", ".join(
                    label for dataset, label in DATASET_LABELS if dataset in datasets
                ),
            ),
            ("Group distance (BL)", group_settings.group_distance),
            (
                "Group identity scope",
                "Recording and group distance"
                if datasets
                & (
                    ExportDataset.GROUPS
                    | ExportDataset.GROUP_RELATIONSHIPS
                    | ExportDataset.EVENT_TIMELINE
                )
                else "Unavailable",
            ),
            (
                "Group translation",
                "Mean displacement of retained fish over one sample interval",
            ),
            ("Minimum group heading speed (BL/s)", MINIMUM_HEADING_SPEED),
            ("Travel direction tolerance (deg)", TRAVEL_DIRECTION_TOLERANCE),
            ("Nearest group criterion", "Minimum inter-group individual distance"),
            ("Fish index convention", "Zero-based recording order"),
            ("Predecessor overlap format", "Group ID: shared fish count"),
            (
                "Singleton handling",
                "Excluded from group-level and weighted group measurements",
            ),
            ("Unavailable measurement representation", "Empty cell"),
        )
        for row, cells in enumerate(recorded_context, start=1):
            metadata.write_row(row, 0, cells)

        # Keep workbook-level provenance without adding rows to the displayed tables.
        workbook.set_properties(
            {"comments": "Blank measurement cells indicate unavailable values."}
        )
        workbook.set_custom_property("ShoalSim software version", application_version())
        workbook.set_custom_property("Source recording path", str(analysis.source))


def _sample_sheet(
    workbook: Workbook, heading: Format, name: str, columns: tuple[str, ...]
) -> Worksheet:
    """
    Create a sample-based table with a fixed header row.

    :param workbook: Workbook receiving the table.
    :param heading: Shared header cell format.
    :param name: Worksheet name.
    :param columns: Column headings in worksheet order.
    :return: Worksheet ready for measurement rows.
    """
    sheet = workbook.add_worksheet(name)
    sheet.freeze_panes(1, 0)
    sheet.write_row(0, 0, columns, heading)
    for column, label in enumerate(columns):
        sheet.set_column(column, column, len(label) + 2)

    return sheet


def _write_population(
    workbook: Workbook, heading: Format, analysis: RunAnalysis
) -> None:
    """
    Export the existing whole-population time series and descriptive statistics.

    :param workbook: Workbook receiving the population tables.
    :param heading: Shared header cell format.
    :param analysis: Population measurements across the recorded samples.
    """
    # Append the replay sample number to preserve the established column positions.
    samples = _sample_sheet(
        workbook, heading, "Samples", (*SAMPLE_HEADERS, _SAMPLE_INDEX)
    )

    # Each row represents an observed snapshot. Use the stored numeric
    # measurements and leave undefined values blank so they cannot count as
    # zeroes in subsequent analysis.
    for row, (sample, time, measurements) in enumerate(
        zip(analysis.recording.samples, analysis.times, analysis.values, strict=True),
        start=1,
    ):
        values = [float(value) if isfinite(value) else None for value in measurements]
        samples.write_row(row, 0, (sample.step, float(time), *values, row))

    summary = workbook.add_worksheet("Summary")
    rows = list(summary_rows(analysis))
    summary.set_column(0, 0, max(len(str(row[0])) for row in rows) + 2)
    summary.set_column(1, len(SUMMARY_HEADERS) - 1, 15)
    summary.write_row(0, 0, SUMMARY_HEADERS, heading)
    for row, cells in enumerate(rows, start=1):
        summary.write_row(row, 0, cells)


def _timeline_events(
    analysis: RunAnalysis, group_settings: SpatialGroupSettings
) -> Iterator[StructuralEvent]:
    """Use cached events or detect them at the workbook's applied group distance.

    :param analysis: Recording and any completed structural event analysis.
    :param group_settings: Connectivity settings for the exported timeline.
    :return: Events in recorded observation and detection order.
    """
    if analysis.group_history and analysis.group_settings == group_settings:
        yield from analysis.structural_events
        return

    config = analysis.recording.config
    tracker = GroupIdentityTracker()
    detector = StructuralEventDetector(config.time_step)
    for sample in analysis.recording.samples:
        connectivity = identify_groups(sample, config, group_settings)
        yield from detector.observe(connectivity, tracker.observe(connectivity))

    yield from detector.finish()


def _write_event_timeline(
    workbook: Workbook,
    heading: Format,
    analysis: RunAnalysis,
    group_settings: SpatialGroupSettings,
) -> None:
    """Write the same event table shown in Analysis, with numeric time and step.

    :param workbook: Workbook receiving the event timeline.
    :param heading: Shared heading cell format.
    :param analysis: Recording and any completed structural event analysis.
    :param group_settings: Connectivity settings for the exported timeline.
    :raises ValueError: The timeline exceeds the XLSX worksheet row limit.
    """
    sheet = _sample_sheet(workbook, heading, "Event Timeline", EVENT_HEADERS)
    sheet.set_column(2, 2, 100)
    for row, event in enumerate(_timeline_events(analysis, group_settings), start=1):
        if row > _MAX_SAMPLE_ROWS:
            raise ValueError("The Event Timeline exceeds the XLSX worksheet row limit.")

        sheet.write_row(row, 0, (event.timestamp, event.step, event_description(event)))


def _write_group_datasets(
    workbook: Workbook,
    heading: Format,
    analysis: RunAnalysis,
    datasets: ExportDataset,
    group_settings: SpatialGroupSettings,
) -> None:
    """
    Stream group observations and sample-level results from the replay measurement path.

    :param workbook: Workbook receiving the selected group-based tables.
    :param heading: Shared header cell format.
    :param analysis: Source snapshots and the applied encounter threshold.
    :param datasets: Selection determining which tables to write.
    :param group_settings: Inclusive connectivity threshold in body lengths.
    :raises ValueError: Group observations exceed the capacity of an XLSX worksheet.
    """
    groups = None
    if ExportDataset.GROUPS in datasets:
        groups = _sample_sheet(
            workbook,
            heading,
            "Groups",
            (
                *_SAMPLE_KEYS,
                "Persistent Group ID",
                "Fish",
                *SAMPLE_HEADERS[2:],
                "Member fish indices",
                "Predecessor overlaps",
                *GROUP_GEOMETRY_HEADERS,
                *MOTION_HEADERS,
                *NEIGHBOUR_HEADERS,
            ),
        )

    relationships = None
    if ExportDataset.GROUP_RELATIONSHIPS in datasets:
        relationships = _sample_sheet(
            workbook,
            heading,
            "Group Relationships",
            (
                *_SAMPLE_KEYS,
                "Source Group ID",
                "Target Group ID",
                *RELATIONSHIP_HEADERS,
            ),
        )

    structure = aggregates = None
    if ExportDataset.GROUP_AGGREGATES in datasets:
        percentage_heading = "Grouped (%)"
        structure_columns = (
            *_SAMPLE_KEYS,
            "Population size",
            "Group count",
            "Singleton count",
            "Grouped individuals",
            percentage_heading,
            "Mean group size",
            "Largest group size",
        )
        structure = _sample_sheet(
            workbook, heading, "Spatial Structure", structure_columns
        )
        percentage = workbook.add_format({"num_format": "0.0%"})
        column = structure_columns.index(percentage_heading)
        structure.set_column(column, column, len(percentage_heading) + 2, percentage)

        aggregate_columns = tuple(
            f"{weight} {metric.label.lower()} ({metric.unit})"
            for metric in _WEIGHTED_METRICS
            for weight in ("Group-weighted", "Individual-weighted")
        )
        aggregates = _sample_sheet(
            workbook,
            heading,
            "Population",
            (
                *_SAMPLE_KEYS,
                *aggregate_columns,
                "Within-group close encounters (pairs)",
            ),
        )

    config = analysis.recording.config
    group_row = relationship_row = 1
    previous = None
    history = (
        analysis.group_history if analysis.group_settings == group_settings else ()
    )
    tracker = GroupIdentityTracker()
    for index, (sample, time) in enumerate(
        zip(analysis.recording.samples, analysis.times, strict=True), start=1
    ):
        keys = (index, sample.step, float(time))
        connectivity = identify_groups(sample, config, group_settings)
        identity = None
        if groups is not None or relationships is not None:
            identity = history[index - 1] if history else tracker.observe(connectivity)
            connectivity = replace(connectivity, persistent_ids=identity.ids)

        measured = measure_groups(
            sample, config, connectivity, analysis.encounter_distance
        )
        dynamics = None
        if identity is not None:
            current = GroupObservation(sample, connectivity)
            dynamics = measure_dynamics(measured, current, config, previous)
            previous = current

        if relationships is not None and dynamics is not None:
            for source_id, neighbours in dynamics.relationships.items():
                if relationship_row + len(neighbours) - 1 > _MAX_SAMPLE_ROWS:
                    raise ValueError(
                        "The Group Relationships dataset exceeds the XLSX row limit."
                    )

                for neighbour in neighbours:
                    relationships.write_row(
                        relationship_row,
                        0,
                        (*keys, group_label(source_id), *relationship_cells(neighbour)),
                    )
                    relationship_row += 1

        if groups is not None:
            assert identity is not None and dynamics is not None
            if group_row + measured.group_count - 1 > _MAX_SAMPLE_ROWS:
                raise ValueError(
                    "The Groups dataset exceeds the XLSX worksheet row limit."
                )

            predecessor_labels: dict[int, list[str]] = {}
            for overlap in identity.overlaps:
                label = group_label(overlap.predecessor_id)
                predecessor_labels.setdefault(overlap.successor_id, []).append(
                    f"{label}: {overlap.shared_fish}"
                )

            for group in measured.groups:
                group_id = identity.ids[group.component_id]
                assert group_id is not None
                members = connectivity.components[group.component_id]
                values = tuple(
                    getattr(group.behaviour, metric.field) for metric in METRICS
                )
                assert group.geometry is not None
                groups.write_row(
                    group_row,
                    0,
                    (
                        *keys,
                        group_label(group_id),
                        group.size,
                        *values,
                        ", ".join(map(str, members)),
                        ", ".join(predecessor_labels.get(group_id, [])) or None,
                        *astuple(group.geometry),
                        *dynamics_cells(dynamics.groups[group.component_id]),
                    ),
                )
                group_row += 1

        if structure is not None and aggregates is not None:
            structure.write_row(
                index,
                0,
                (
                    *keys,
                    measured.population_size,
                    measured.group_count,
                    measured.singleton_count,
                    measured.grouped_count,
                    measured.grouped_fraction,
                    measured.mean_group_size,
                    measured.largest_group_size,
                ),
            )
            values = []
            for metric in _WEIGHTED_METRICS:
                means = getattr(measured.aggregate, metric.field)
                values.extend((means.group_weighted, means.individual_weighted))

            aggregates.write_row(
                index, 0, (*keys, *values, measured.aggregate.close_encounters)
            )
