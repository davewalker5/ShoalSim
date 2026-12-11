"""Decode group evidence from ShoalSim's workbook export formats."""

from __future__ import annotations

from math import isfinite
from re import fullmatch
from typing import TYPE_CHECKING

from shoalsim.analysis.structural_events import EventStatus, StructuralEventType
from shoalsim.experiment.models import GroupSample, Number, StructuralObservation

if TYPE_CHECKING:
    from openpyxl.workbook import Workbook


def structural_observation(
    kind: StructuralEventType,
    description: str,
    time: Number,
    next_time: Number | None,
    row: int,
) -> StructuralObservation:
    """Decode a typed structural event and its next-sample persistence check.

    :param kind: Exported type of membership or lifecycle transition.
    :param description: Display text from the typed event timeline.
    :param time: First recorded observation of the transition, in seconds.
    :param next_time: Next recorded sample time, if coverage permits a check.
    :param row: One-based workbook row.
    :return: Structural observation with pre- and post-transition groups.
    :raises ValueError: The event description or persistence status is invalid.
    """
    # Schema 8 workbooks exist with both separators in the display text.
    fields = description.replace(" : ", " · ").split(" · ")
    initial = fields[0] == "Initial sample" or fields[0].startswith("Initial sample - ")
    if fields[0] == "Initial sample":
        fields.pop(0)
    elif initial:
        fields[0] = fields[0].removeprefix("Initial sample - ")

    if len(fields) != 3:
        raise ValueError(f"invalid structure event in Event Timeline row {row}")

    transition, count, status_text = fields
    match = fullmatch(r"([0-9,]+) fish(?:, ([0-9,]+) persisted)?", count)
    if match is None or status_text not in EventStatus:
        raise ValueError(
            f"invalid structure event evidence in Event Timeline row {row}"
        )

    status = EventStatus(status_text)
    if status != EventStatus.UNVERIFIED and next_time is None:
        raise ValueError(f"missing persistence sample for Event Timeline row {row}")

    before, arrow, after = transition.partition(" → ")
    if not arrow and kind == StructuralEventType.FORMATION:
        before, after = "", before

    groups = []
    for side in (before, after):
        labels = () if side.lower() in ("", "ungrouped") else tuple(side.split(", "))
        if any(fullmatch(r"G[1-9][0-9]*", label) is None for label in labels):
            raise ValueError(f"invalid group labels in Event Timeline row {row}")

        groups.append(labels)

    fish = int(match[1].replace(",", ""))
    persisted = int(match[2].replace(",", "")) if match[2] else None
    if persisted is not None and persisted > fish:
        raise ValueError(f"invalid persisted fish count in Event Timeline row {row}")

    return StructuralObservation(
        kind,
        status,
        time,
        next_time if status != EventStatus.UNVERIFIED else None,
        groups[0],
        groups[1],
        fish,
        persisted,
        initial,
        row,
    )


def read_group_samples(
    workbook: Workbook, times: tuple[Number, ...]
) -> tuple[GroupSample, ...]:
    """Read persistent group sizes and order values at recorded sample times.

    :param workbook: Open analysis workbook.
    :param times: Recorded Population time axis in seconds.
    :return: Group evidence, empty if persistent group readings were not exported.
    :raises ValueError: A group row is malformed or conflicts with the time axis.
    """
    if "Groups" not in workbook.sheetnames:
        return ()

    rows = workbook["Groups"].values
    headings = next(rows, ())
    if "Persistent Group ID" not in headings:
        return ()

    columns = (
        "Simulation time (s)",
        "Persistent Group ID",
        "Fish",
        "Polarisation (unitless)",
        "Rotational order (unitless)",
    )
    if any(headings.count(column) != 1 for column in columns):
        raise ValueError(
            "Groups requires unique time, identity, size and order columns"
        )

    indices = tuple(headings.index(column) for column in columns)
    valid_times = set(times)
    samples = []
    seen = set()
    for row_number, row in enumerate(rows, start=2):
        if all(value is None for value in row):
            continue

        time, group, fish, polarisation, rotation = (row[index] for index in indices)
        if (
            type(time) not in (int, float)
            or time not in valid_times
            or not isinstance(group, str)
            or fullmatch(r"G[1-9][0-9]*", group) is None
            or type(fish) is not int
            or fish < 2
            or (time, group) in seen
        ):
            raise ValueError(f"invalid time, group or size in Groups row {row_number}")

        # An undefined order measurement is still a valid sighting of the group.
        for value in (polarisation, rotation):
            if value is not None and (
                type(value) not in (int, float) or not isfinite(value)
            ):
                raise ValueError(
                    f"invalid order measurement in Groups row {row_number}"
                )

        seen.add((time, group))
        samples.append(
            GroupSample(group, time, row_number, fish, polarisation, rotation)
        )

    return tuple(samples)
