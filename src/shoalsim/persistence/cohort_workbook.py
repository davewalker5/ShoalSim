"""Read persistent fish assignments from a matching run analysis workbook."""

from __future__ import annotations

from pathlib import Path
from re import fullmatch
from typing import TYPE_CHECKING
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile

from shoalsim.analysis.cohort import (
    TIME_TOLERANCE,
    GroupContext,
    recorded_time,
    same_time,
)
from shoalsim.experiment.workbook import (
    SUPPORTED_EXPORT_SCHEMAS,
    metadata_number,
    read_structure_samples,
    workbook_fields,
)
from shoalsim.persistence.recording import RunRecording

if TYPE_CHECKING:
    from openpyxl.workbook import Workbook

_GROUP_COLUMNS = (
    "Sample index",
    "Simulation step",
    "Simulation time (s)",
    "Persistent Group ID",
    "Fish",
    "Member fish indices",
)


def _read_assignments(
    workbook: Workbook, recording: RunRecording
) -> dict[int, dict[int, str]]:
    """Read the complete exported partition, with singleton fish omitted.

    :param workbook: Workbook containing the Groups dataset.
    :param recording: Recording supplying the sample axis and fish ID range.
    :return: Group labels mapped by simulation step and fish index.
    :raises ValueError: The sheet is missing or rows conflict with the recording.
    """
    if "Groups" not in workbook.sheetnames:
        raise ValueError("Workbook requires the individual group measurements dataset.")

    rows = workbook["Groups"].values
    headings = next(rows, ())
    if any(headings.count(column) != 1 for column in _GROUP_COLUMNS):
        raise ValueError("Groups requires persistent IDs and member fish indices.")

    columns = tuple(headings.index(column) for column in _GROUP_COLUMNS)
    assignments: dict[int, dict[int, str]] = {}
    seen: set[tuple[int, str]] = set()
    for row_number, row in enumerate(rows, start=2):
        if all(value is None for value in row):
            continue

        index, step, time, label, size, ids = (row[column] for column in columns)
        if (
            type(index) is not int
            or not 1 <= index <= len(recording.samples)
            or type(step) is not int
            or step != recording.samples[index - 1].step
            or type(time) not in (int, float)
            or not same_time(time, recorded_time(recording, step))
            or not isinstance(label, str)
            or fullmatch(r"G[1-9][0-9]*", label) is None
            or (step, label) in seen
            or type(size) is not int
            or size < 2
            or not isinstance(ids, str)
            or fullmatch(r"[0-9]+(?:, *[0-9]+)*", ids) is None
        ):
            raise ValueError(
                f"Invalid sample, group or member list in Groups row {row_number}."
            )

        members = {int(fish) for fish in ids.split(",")}
        sample = assignments.setdefault(step, {})
        if (
            len(members) != size
            or len(ids.split(",")) != size
            or max(members) >= recording.config.population
            or members.intersection(sample)
        ):
            raise ValueError(
                f"Inconsistent fish assignments in Groups row {row_number}."
            )

        seen.add((step, label))
        sample.update(dict.fromkeys(members, label))

    return assignments


def _read_context(workbook: Workbook, recording: RunRecording) -> GroupContext:
    """Validate workbook provenance before accepting its group labels.

    :param workbook: Open run analysis workbook.
    :param recording: Recording whose bytes and settings must match.
    :return: Group context with the workbook's recorded analytical distances.
    :raises ValueError: Provenance or membership is missing or inconsistent.
    """
    metadata = workbook_fields(workbook, "Metadata")
    if not recording.source_checksum or (
        metadata.get("Checksum (SHA-256)") != recording.source_checksum
    ):
        raise ValueError("Workbook source checksum does not match the recording.")

    schema = metadata_number(metadata, "Export schema version")
    if schema is None or schema not in SUPPORTED_EXPORT_SCHEMAS:
        raise ValueError("Unsupported or missing group workbook export schema.")

    if (
        metadata.get("Fish index convention") != "Zero-based recording order"
        or str(metadata.get("Samples")).replace(",", "") != str(len(recording.samples))
        or metadata_number(metadata, "Population (fish)") != recording.config.population
        or metadata_number(metadata, "Sample interval (steps)") != recording.interval
    ):
        raise ValueError("Workbook coverage or fish index convention does not match.")

    encounter = metadata_number(metadata, "Encounter threshold (BL)")
    distance = metadata_number(metadata, "Group distance (BL)")
    if encounter is None or distance is None or min(encounter, distance) < 0:
        raise ValueError("Workbook requires valid encounter and group distances.")

    assignments = _read_assignments(workbook, recording)
    if "Spatial Structure" in workbook.sheetnames:
        # A sample absent from Groups represents no groups in a complete export.
        # Cross-check that interpretation when population structure was saved.
        times = tuple(
            recorded_time(recording, sample.step) for sample in recording.samples
        )
        structure = read_structure_samples(
            workbook, times, time_tolerance=TIME_TOLERANCE
        )
        for snapshot, counts in zip(recording.samples, structure, strict=True):
            labels = assignments.get(snapshot.step, {})
            if (
                counts.population != recording.config.population
                or len(labels) != counts.population - counts.singletons
                or len(set(labels.values())) != counts.groups
            ):
                raise ValueError(
                    f"Groups and Spatial Structure disagree at step {snapshot.step}."
                )

    return GroupContext(assignments, encounter, distance, int(schema))


def load_group_context(path: Path, recording: RunRecording) -> GroupContext:
    """Read saved group context without changing the source workbook.

    :param path: Run analysis workbook path.
    :param recording: Validated run recording.
    :return: Group context tied to the recording checksum.
    :raises ValueError: The workbook cannot be read or fails validation.
    """
    try:
        from openpyxl import load_workbook
        from openpyxl.utils.exceptions import InvalidFileException
    except ImportError as error:
        raise ValueError(
            "Cohort workbook support requires shoal-sim[analysis]."
        ) from error

    try:
        workbook = load_workbook(path, read_only=True, data_only=True)
        try:
            return _read_context(workbook, recording)
        finally:
            workbook.close()

    except (
        OSError,
        BadZipFile,
        InvalidFileException,
        ParseError,
        KeyError,
        IndexError,
        ValueError,
    ) as error:
        raise ValueError(f"{path}: {error}") from error
