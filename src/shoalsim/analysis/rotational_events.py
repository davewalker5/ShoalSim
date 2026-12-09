"""Detect persistent rotational organisation in recorded groups."""

from collections import defaultdict
from dataclasses import dataclass
from enum import StrEnum
from math import isclose, isfinite, ulp
from sys import float_info

from shoalsim.analysis.structural_events import StructuralEvent, StructuralEventType


@dataclass(frozen=True)
class RotationalSettings:
    """Unitless thresholds and persistence durations in simulated seconds."""

    establishment_threshold: float = 0.70
    loss_threshold: float = 0.50
    establishment_persistence: float = 2.0
    loss_persistence: float = 2.0

    def __post_init__(self) -> None:
        """Reject invalid thresholds and durations.

        :raises ValueError: A detection parameter is outside its supported range.
        """
        for threshold in (self.establishment_threshold, self.loss_threshold):
            if type(threshold) not in (int, float) or not 0 <= threshold <= 1:
                raise ValueError("Rotational order thresholds must be between 0 and 1.")

        if self.loss_threshold > self.establishment_threshold:
            raise ValueError(
                "The loss threshold must not exceed the establishment threshold."
            )

        for duration in (self.establishment_persistence, self.loss_persistence):
            if (
                type(duration) not in (int, float)
                or not 0 <= duration <= float_info.max
            ):
                raise ValueError(
                    "Rotational order persistence must be finite and non-negative."
                )


class RotationalEventType(StrEnum):
    """Transitions supported by the sampled rotational order evidence."""

    ESTABLISHED = "Rotational Order Established"
    LOST = "Rotational Order Lost"


class IntervalEnd(StrEnum):
    """Evidence that bounds a retrospectively established interval."""

    LOSS = "Rotational order lost"
    DISSOLUTION = "Group dissolved"
    REORGANISATION = "Group reorganisation"
    RECORDING_END = "Recording ended"


@dataclass(frozen=True)
class GroupRotation:
    """Rotational order for an extant persistent group, including undefined values."""

    group_id: int
    value: float | None


@dataclass(frozen=True)
class RotationSample:
    """Group readings at one recorded simulation step and time in seconds."""

    step: int
    timestamp: float
    groups: tuple[GroupRotation, ...]


@dataclass(frozen=True)
class RotationalEvent:
    """Confirmed transition with evidence from its onset and confirmation samples."""

    event_id: str
    kind: RotationalEventType
    group_id: int
    onset_step: int
    timestamp: float
    confirmation_step: int
    confirmation_time: float
    onset_value: float
    confirmation_value: float
    threshold: float
    persistence: float
    settings: RotationalSettings

    @property
    def previously_ordered(self) -> bool:
        """Return whether the group was ordered before this transition."""
        return self.kind is RotationalEventType.LOST

    @property
    def ordered(self) -> bool:
        """Return whether the group is ordered following this transition."""
        return self.kind is RotationalEventType.ESTABLISHED


@dataclass(frozen=True)
class RotationalInterval:
    """Retrospective ordered interval bounded by the evidence and lifecycle."""

    establishment: RotationalEvent
    end: float
    end_reason: IntervalEnd
    loss: RotationalEvent | None = None
    starts_at_recording_boundary: bool = False

    @property
    def group_id(self) -> int:
        """Return the persistent group identifier."""
        return self.establishment.group_id

    @property
    def start(self) -> float:
        """Return the first supported ordered timestamp in seconds."""
        return self.establishment.timestamp

    @property
    def start_reason(self) -> str:
        """Describe whether the first supported observation is coverage-limited."""
        if self.starts_at_recording_boundary:
            return "Ordered at recording start"

        return "Rotational order established"

    @property
    def duration(self) -> float:
        """Return the observed duration in simulated seconds."""
        return self.end - self.start

    @property
    def truncated(self) -> bool:
        """Return whether either bound is limited by recording coverage."""
        return (
            self.starts_at_recording_boundary
            or self.end_reason is IntervalEnd.RECORDING_END
        )


@dataclass(frozen=True)
class RotationGap:
    """Interval over which an extant group has unavailable rotational readings."""

    group_id: int
    start: float
    end: float


@dataclass(frozen=True)
class RotationalDetection:
    """Reproducible behavioural events, intervals and gaps for a recording."""

    settings: RotationalSettings = RotationalSettings()
    events: tuple[RotationalEvent, ...] = ()
    intervals: tuple[RotationalInterval, ...] = ()
    gaps: tuple[RotationGap, ...] = ()


@dataclass
class _GroupState:
    """Detection state for one group between structural boundaries."""

    establishment: RotationalEvent | None = None
    candidate: tuple[RotationSample, float] | None = None
    gap_start: float | None = None

    def close_interval(
        self,
        timestamp: float,
        reason: IntervalEnd,
        first_step: int,
        loss: RotationalEvent | None = None,
    ) -> RotationalInterval | None:
        """End the current ordered interval at its behavioural or structural bound.

        :param timestamp: Interval end in simulated seconds.
        :param reason: Evidence for the end.
        :param first_step: First recorded simulation step.
        :param loss: Confirmed loss event when applicable.
        :return: Ended interval if one was established.
        """
        establishment = self.establishment
        self.establishment = None
        if establishment is None:
            return None

        return RotationalInterval(
            establishment,
            timestamp,
            reason,
            loss,
            establishment.onset_step == first_step,
        )


def _reorganisations(events: tuple[StructuralEvent, ...]) -> dict[int, set[int]]:
    """Index groups participating in observed mergers and splits by step.

    :param events: Existing structural events, including provisional observations.
    :return: Groups to reassess at each reorganisation.
    """
    resets = defaultdict(set)
    for event in events:
        if event.kind in (StructuralEventType.MERGER, StructuralEventType.SPLIT):
            resets[event.step].update(
                group.group_id for group in (*event.before, *event.after)
            )

    return resets


def detect_rotational_order(
    samples: tuple[RotationSample, ...],
    structural_events: tuple[StructuralEvent, ...],
    settings: RotationalSettings,
) -> RotationalDetection:
    """Detect hysteretic transitions using consecutive valid recorded observations.

    :param samples: Chronological observations with all extant group identities.
    :param structural_events: Existing structural changes in the same recording.
    :param settings: Establishment and loss thresholds and persistence in seconds.
    :return: Confirmed events in onset order, ordered intervals and missing-data spans.
    :raises ValueError: Steps, timestamps or group identifiers are inconsistent.
    """
    if not samples:
        return RotationalDetection(settings)

    states: dict[int, _GroupState] = {}
    events: list[RotationalEvent] = []
    intervals: list[RotationalInterval] = []
    gaps: list[RotationGap] = []
    first_step = samples[0].step
    reorganisations = _reorganisations(structural_events)
    previous_step = -1
    previous_time = -1.0
    for sample in samples:
        if (
            sample.step <= previous_step
            or not isfinite(sample.timestamp)
            or sample.timestamp < max(0.0, previous_time)
        ):
            raise ValueError("Rotational observations must be in chronological order.")

        previous_step, previous_time = sample.step, sample.timestamp
        present = {group.group_id for group in sample.groups}
        if len(present) != len(sample.groups):
            raise ValueError("Each group must have one rotational reading per sample.")

        resets = reorganisations.get(sample.step, set())
        for group_id in sorted((states.keys() - present) | (states.keys() & resets)):
            state = states.pop(group_id)
            reason = (
                IntervalEnd.REORGANISATION
                if group_id in resets
                else IntervalEnd.DISSOLUTION
            )
            if interval := state.close_interval(sample.timestamp, reason, first_step):
                intervals.append(interval)

            if state.gap_start is not None:
                gaps.append(RotationGap(group_id, state.gap_start, sample.timestamp))

        for group in sample.groups:
            state = states.setdefault(group.group_id, _GroupState())
            value = group.value
            if value is None or not 0 <= value <= 1:
                # A missing observation breaks persistence. Keep prior evidence
                # of establishment, but mark this span as unassessable.
                state.candidate = None
                if state.gap_start is None:
                    state.gap_start = sample.timestamp

                continue

            if state.gap_start is not None:
                gaps.append(
                    RotationGap(group.group_id, state.gap_start, sample.timestamp)
                )
                state.gap_start = None

            event = _transition(
                sample, group.group_id, value, state, settings, len(events)
            )
            if event is None:
                continue

            events.append(event)
            if event.ordered:
                state.establishment = event
            elif interval := state.close_interval(
                event.timestamp, IntervalEnd.LOSS, first_step, event
            ):
                intervals.append(interval)

    end = samples[-1].timestamp
    for group_id, state in states.items():
        if interval := state.close_interval(end, IntervalEnd.RECORDING_END, first_step):
            intervals.append(interval)

        if state.gap_start is not None:
            gaps.append(RotationGap(group_id, state.gap_start, end))

    return RotationalDetection(
        settings,
        tuple(sorted(events, key=lambda event: (event.timestamp, event.group_id))),
        tuple(
            sorted(intervals, key=lambda interval: (interval.start, interval.group_id))
        ),
        tuple(gaps),
    )


def _transition(
    sample: RotationSample,
    group_id: int,
    value: float,
    state: _GroupState,
    settings: RotationalSettings,
    event_index: int,
) -> RotationalEvent | None:
    """Advance or cancel the pending transition using the current valid reading.

    :param sample: Current recorded observation.
    :param group_id: Persistent identity being assessed.
    :param value: Unitless rotational order in [0, 1].
    :param state: Group state whose pending candidate is updated.
    :param settings: Detection criteria for the run.
    :param event_index: Number of previously confirmed events.
    :return: Transition if sufficient recorded evidence is now available.
    """
    if state.establishment is None:
        kind = RotationalEventType.ESTABLISHED
        threshold = settings.establishment_threshold
        duration = settings.establishment_persistence
        qualifies = value >= threshold
    else:
        kind = RotationalEventType.LOST
        threshold = settings.loss_threshold
        duration = settings.loss_persistence
        qualifies = value < threshold

    if not qualifies:
        state.candidate = None
        return None

    if state.candidate is None:
        state.candidate = (sample, value)

    onset, onset_value = state.candidate
    elapsed = sample.timestamp - onset.timestamp
    # The timestamp subtraction can lose precision late in a recording.
    tolerance = max(ulp(sample.timestamp), ulp(onset.timestamp))
    if elapsed < duration and not (
        elapsed > 0 and isclose(elapsed, duration, rel_tol=0, abs_tol=tolerance)
    ):
        return None

    state.candidate = None
    return RotationalEvent(
        f"rotation-{event_index + 1}",
        kind,
        group_id,
        onset.step,
        onset.timestamp,
        sample.step,
        sample.timestamp,
        onset_value,
        value,
        threshold,
        duration,
        settings,
    )
