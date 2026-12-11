"""Correlate sampled group transitions into evidence-linked candidate episodes."""

from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import groupby

from shoalsim.analysis.structural_events import EventStatus, StructuralEventType
from shoalsim.experiment.models import (
    GroupOrderEvent,
    GroupSample,
    Number,
    RunInput,
    StructuralObservation,
)

EPISODE_RULE = "shared-group-episodes/v1"
_LIFECYCLE = {
    StructuralEventType.FORMATION,
    StructuralEventType.DISSOLUTION,
    StructuralEventType.SPLIT,
    StructuralEventType.MERGER,
}
_SECONDS_PER_MINUTE = 60
_NEIGHBOUR_SAMPLES = 1


@dataclass(frozen=True)
class EventCount:
    """Raw observations, grouped by type and exported persistence status."""

    kind: str
    status: EventStatus
    count: int
    per_minute: float | None


@dataclass(frozen=True)
class BehaviouralEpisode:
    """A candidate association with explicit boundaries and source references."""

    kind: str
    status: EventStatus
    groups: tuple[str, ...]
    onset_s: Number
    last_evidence_s: Number
    inspection_start_s: Number
    inspection_end_s: Number
    starts_at_recording_boundary: bool
    ends_at_recording_boundary: bool
    reintegration_observed: bool | None
    structural_rows: tuple[int, ...]
    rotation_rows: tuple[int, ...]
    measurements: tuple[GroupSample, ...]


@dataclass(frozen=True)
class RunEpisodes:
    """Raw timeline evidence alongside non-overlapping assignments of its rows."""

    run_id: str
    coverage_s: tuple[Number, Number]
    recording: str | None
    timeline: tuple[StructuralObservation, ...] | None
    rotations: tuple[GroupOrderEvent, ...] | None
    initial_observations: int | None
    counts: tuple[EventCount, ...]
    episodes: tuple[BehaviouralEpisode, ...]
    confirmed_lifecycle_count: int | None
    confirmed_lifecycle_per_minute: float | None
    reintegration_count: int | None
    recommended: BehaviouralEpisode | None


def _groups(event: StructuralObservation) -> set[str]:
    """Identify the run-local groups taking part in an observation.

    :param event: Structural observation.
    :return: Group labels observed on either side of the transition.
    """
    return set(event.before) | set(event.after)


def _anchor_components(
    events: tuple[StructuralObservation, ...],
) -> list[list[StructuralObservation]]:
    """Cluster lifecycle events observed together through shared group identities.

    :param events: Noninitial timeline rows in time order.
    :return: Independent lifecycle components with related membership rows.
    """
    components = []
    for _, sample_rows in groupby(events, key=lambda event: event.onset_s):
        sample = tuple(sample_rows)
        same_time = []
        for event in sample:
            if event.kind not in _LIFECYCLE:
                continue

            groups = _groups(event)
            remaining = []
            related = [event]
            for component in same_time:
                if any(groups & _groups(item) for item in component):
                    related.extend(component)
                else:
                    remaining.append(component)

            same_time = [*remaining, related]

        # Membership changes support one existing candidate. They cannot link
        # otherwise independent lifecycle transitions into a single incident.
        for event in sample:
            if event.kind in _LIFECYCLE:
                continue

            for component in same_time:
                if any(
                    _groups(event) & _groups(anchor)
                    for anchor in component
                    if anchor.kind in _LIFECYCLE
                ):
                    component.append(event)
                    break

        components.extend(
            sorted(same_time, key=lambda group: min(item.row for item in group))
        )

    return components


def _reintegrations(
    components: list[list[StructuralObservation]],
) -> list[list[StructuralObservation]]:
    """Connect a confirmed split to the next compatible confirmed merger.

    :param components: Independent same-sample lifecycle evidence.
    :return: Consolidated components, in order of their first evidence.
    """
    assembled = []
    active: list[tuple[list[StructuralObservation], set[str]]] = []
    for component in components:
        significant = [
            item
            for item in component
            if item.kind
            in (
                StructuralEventType.SPLIT,
                StructuralEventType.MERGER,
                StructuralEventType.DISSOLUTION,
            )
        ]
        mergers = [
            set(item.before)
            for item in significant
            if item.kind == StructuralEventType.MERGER
            and item.status == EventStatus.CONFIRMED
        ]
        touched = set().union(*(_groups(item) for item in significant))
        owners = [
            prior
            for prior, branches in active
            if prior[0].onset_s < component[0].onset_s
            and any(len(branches & sources) >= 2 for sources in mergers)
        ]

        # Any intervening observed reorganisation or dissolution breaks this
        # direct lineage link. An ambiguous pair remains a separate episode.
        active = [
            (prior, branches) for prior, branches in active if not branches & touched
        ]
        if len(owners) == 1:
            owners[0].extend(component)
            continue

        assembled.append(component)
        # Multiple simultaneous split records do not identify a single branch set.
        splits = [
            item
            for item in significant
            if item.kind == StructuralEventType.SPLIT
            and item.status == EventStatus.CONFIRMED
        ]
        if len(splits) == 1:
            active.append((component, set(splits[0].after)))

    return assembled


def _rotation_owners(
    components: list[list[StructuralObservation]],
    rotations: tuple[GroupOrderEvent, ...],
    indices: dict[Number, int],
) -> tuple[dict[int, list[GroupOrderEvent]], list[GroupOrderEvent]]:
    """Associate each rotation row with at most one nearby lifecycle boundary.

    :param components: Consolidated structural episode evidence.
    :param rotations: Confirmed rotation observations.
    :param indices: Mapping from recorded time to sample index.
    :return: Assigned rotations by episode index and independent rotation events.
    """
    boundaries = defaultdict(list)
    for index, component in enumerate(components):
        for item in component:
            if item.kind in _LIFECYCLE:
                for group in _groups(item):
                    boundaries[(indices[item.onset_s], group)].append(index)

    assignments = defaultdict(list)
    independent = []
    for event in rotations:
        time = indices[event.onset_s]
        candidates = [
            (abs(offset), index)
            for offset in range(-_NEIGHBOUR_SAMPLES, _NEIGHBOUR_SAMPLES + 1)
            for index in boundaries[(time + offset, event.group)]
        ]
        if candidates:
            _, index = min(candidates)
            assignments[index].append(event)
        else:
            independent.append(event)

    return assignments, independent


def _classification(
    structural: list[StructuralObservation],
) -> tuple[str, EventStatus, bool | None]:
    """Name a candidate from its strongest lifecycle evidence.

    :param structural: Assigned structural evidence in one episode.
    :return: Candidate label, anchor status and possible reintegration outcome.
    """
    divisions = [row for row in structural if row.kind == StructuralEventType.SPLIT]
    mergers = [row for row in structural if row.kind == StructuralEventType.MERGER]
    if divisions and mergers and divisions[0].onset_s < mergers[-1].onset_s:
        return "Fragmentation and reintegration", EventStatus.CONFIRMED, True

    priority = (
        (StructuralEventType.SPLIT, "Fragmentation"),
        (StructuralEventType.MERGER, "Coalescence"),
        (StructuralEventType.DISSOLUTION, "Dissolution"),
        (StructuralEventType.FORMATION, "Formation"),
    )
    for kind, label in priority:
        anchors = [item for item in structural if item.kind == kind]
        if anchors:
            statuses = {item.status for item in anchors}
            status = next(value for value in EventStatus if value in statuses)
            return label, status, False if divisions else None

    return "Order transition", EventStatus.CONFIRMED, None


@dataclass(frozen=True)
class _SampleIndex:
    """Time and group lookups shared across the candidates in one run."""

    times: tuple[Number, ...]
    indices: dict[Number, int]
    measurements: dict[tuple[Number, str], GroupSample]


def _episode(
    structural: list[StructuralObservation],
    rotations: list[GroupOrderEvent],
    samples: _SampleIndex,
) -> BehaviouralEpisode:
    """Bound a candidate and collect measurements for inspecting its transitions.

    :param structural: Assigned structural event rows.
    :param rotations: Assigned confirmed rotational events.
    :param samples: Validated recording time axis and group rows.
    :return: Candidate with workbook references and a clipped replay interval.
    """
    kind, status, reintegration = _classification(structural)
    times = samples.times
    transitions = [item.onset_s for item in (*structural, *rotations)]
    first = min(transitions)
    last = max(
        [
            *transitions,
            *(item.check_s for item in structural if item.check_s is not None),
            *(item.confirmation_s for item in rotations),
        ]
    )
    first_index = samples.indices[first]

    # Rotation confirmation is printed to limited precision. Resolve it to
    # the nearest recorded time without searching the rest of the trajectory.
    right = min(bisect_left(times, last), len(times) - 1)
    left = max(right - 1, samples.indices[max(transitions)])
    last_index = min((left, right), key=lambda index: abs(times[index] - last))
    start = max(0, first_index - _NEIGHBOUR_SAMPLES)
    end = min(len(times) - 1, last_index + _NEIGHBOUR_SAMPLES)
    groups = tuple(
        sorted(
            set().union(*(_groups(item) for item in structural))
            | {item.group for item in rotations},
            key=lambda group: int(group[1:]),
        )
    )

    # Compare exact group readings at boundaries instead of interpolating
    # across a split, merger or change of persistent identity.
    evidence_times = {times[start], times[end], times[last_index], *transitions}
    evidence_times.update(
        times[max(0, samples.indices[time] - 1)] for time in transitions
    )
    evidence_times.update(
        item.check_s for item in structural if item.check_s is not None
    )
    measurements = tuple(
        samples.measurements[(time, group)]
        for time in sorted(evidence_times)
        for group in groups
        if (time, group) in samples.measurements
    )
    return BehaviouralEpisode(
        kind,
        status,
        groups,
        first,
        times[last_index],
        times[start],
        times[end],
        start == 0,
        end == len(times) - 1,
        reintegration,
        tuple(sorted(item.row for item in structural)),
        tuple(sorted(item.row for item in rotations)),
        measurements,
    )


def analyse_episodes(run: RunInput) -> RunEpisodes:
    """Separate raw observations from candidate episodes for a single replicate.

    :param run: Validated workbook inputs for one experiment run.
    :return: Availability, event frequencies and inspectable episode evidence.
    """
    timeline = run.structural_events
    rotations = run.group_order.events if run.group_order is not None else None
    events = tuple(
        sorted(
            (item for item in timeline or () if not item.initial),
            key=lambda item: (item.onset_s, item.row),
        )
    )
    times = run.series[0].times
    samples = _SampleIndex(
        times,
        {time: index for index, time in enumerate(times)},
        {(sample.time_s, sample.group): sample for sample in run.group_samples},
    )
    components = _reintegrations(_anchor_components(events))
    assignments, independent = _rotation_owners(
        components, rotations or (), samples.indices
    )
    episodes = [
        _episode(component, assignments.get(index, []), samples)
        for index, component in enumerate(components)
    ]
    episodes.extend(_episode([], [event], samples) for event in independent)

    counts = Counter((str(item.kind), item.status) for item in events)
    counts.update((str(item.kind), EventStatus.CONFIRMED) for item in rotations or ())
    duration = run.last_time - run.first_time
    ordered = tuple(
        sorted(episodes, key=lambda item: (item.onset_s, item.kind, item.groups))
    )
    confirmed = tuple(
        item
        for item in ordered
        if item.structural_rows and item.status == EventStatus.CONFIRMED
    )

    # Prefer a linked reintegration for replay, then a confirmed split or merger.
    recommended = next(
        (item for item in confirmed if item.reintegration_observed), None
    )
    if recommended is None:
        recommended = next(
            (
                item
                for item in confirmed
                if item.kind in ("Fragmentation", "Coalescence")
            ),
            None,
        )

    recording = run.folder / "recording.json"
    return RunEpisodes(
        run.folder.name,
        (run.first_time, run.last_time),
        f"{run.folder.name}/{recording.name}" if recording.is_file() else None,
        timeline,
        rotations,
        sum(item.initial for item in timeline) if timeline is not None else None,
        tuple(
            EventCount(
                kind,
                status,
                count,
                count * _SECONDS_PER_MINUTE / duration if duration else None,
            )
            for (kind, status), count in sorted(counts.items())
        ),
        ordered,
        len(confirmed) if timeline is not None else None,
        len(confirmed) * _SECONDS_PER_MINUTE / duration
        if timeline is not None and duration
        else None,
        sum(item.reintegration_observed is True for item in ordered)
        if timeline is not None
        else None,
        recommended,
    )
