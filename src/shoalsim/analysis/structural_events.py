"""Detect sampled changes in persistent group identity and fish membership."""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from enum import StrEnum
from math import isfinite

from shoalsim.analysis.group_identity import GroupIdentity, MembershipOverlap
from shoalsim.model.spatial import SpatialGroups

_MINIMUM_LINEAGE_FISH = 2
_MINIMUM_LINEAGE_FRACTION = 0.5


class StructuralEventType(StrEnum):
    """Kinds of changes observable between recorded samples."""

    FORMATION = "Group formation"
    DISSOLUTION = "Group dissolution"
    MERGER = "Group merger"
    SPLIT = "Group split"
    DEPARTURE = "Individual departure"
    ARRIVAL = "Individual arrival"
    TRANSFER = "Individual transfer"


class EventStatus(StrEnum):
    """Outcome of looking for persistence at the next sample."""

    CONFIRMED = "Confirmed"
    TRANSIENT = "Transient"
    UNVERIFIED = "Unverified"


@dataclass(frozen=True)
class EventGroup:
    """Persistent group ID and its population at one side of the transition."""

    group_id: int
    size: int


@dataclass(frozen=True)
class StructuralEvent:
    """Raw transition and its persistence evidence at recorded resolution.

    The preceding step bounds when the change could have occurred. The event
    step and timestamp identify the first observation showing it. A check step
    identifies the observation used to assess persistence, if one exists.
    """

    event_id: int
    kind: StructuralEventType
    step: int
    timestamp: float
    previous_step: int | None
    before: tuple[EventGroup, ...]
    after: tuple[EventGroup, ...]
    fish_indices: tuple[int, ...]
    lineage: tuple[MembershipOverlap, ...]
    status: EventStatus = EventStatus.UNVERIFIED
    check_step: int | None = None
    persistent_fish_indices: tuple[int, ...] = ()


_Membership = tuple[int | None, ...]
_Cohorts = dict[tuple[int | None, int | None], list[int]]


class StructuralEventDetector:
    """Keep raw transitions and check each against one later observation."""

    def __init__(self, time_step: float) -> None:
        """Start an event stream for a single run.

        :param time_step: Simulation seconds per step.
        :raises ValueError: The time step is non-positive or non-finite.
        """
        if not isfinite(time_step) or time_step <= 0:
            raise ValueError("Structural events require a positive, finite time step.")

        self._time_step = time_step
        self._step: int | None = None
        self._membership: _Membership = ()
        self._next_id = 1
        self._pending: list[StructuralEvent] = []
        self._cohorts: _Cohorts = {}

    def observe(
        self, groups: SpatialGroups, identity: GroupIdentity
    ) -> tuple[StructuralEvent, ...]:
        """Record one transition and resolve the preceding transition's status.

        :param groups: Current sample connectivity in stable fish order.
        :param identity: Identity assigned by the run's group tracker.
        :return: The previous sample's events, assessed using this observation.
        :raises ValueError: The observation is out of order or incompatible.
        """
        if len(identity.ids) != len(groups.components):
            raise ValueError("Event identities must align with sample components.")

        if self._step is not None and (
            groups.step <= self._step or len(groups.membership) != len(self._membership)
        ):
            raise ValueError(
                "Event samples must be chronological with fixed fish count."
            )

        # Translate sample-local components into persistent group IDs in fish
        # order. An isolated fish has no group ID.
        membership = tuple(identity.ids[component] for component in groups.membership)
        sizes = Counter(group_id for group_id in membership if group_id is not None)
        new_groups = sizes.keys() - set(self._membership)

        # Assess the previous transition while its fish are still grouped by
        # their source and destination from that transition.
        assessed = tuple(
            self._assess(event, groups.step, membership, sizes, new_groups)
            for event in self._pending
        )
        before = Counter(
            group_id for group_id in self._membership if group_id is not None
        )

        # Collect fish that made the same membership change. This also keeps
        # fish that stayed together, which can count towards a merger or split.
        cohorts: _Cohorts = defaultdict(list)
        for fish, target in enumerate(membership):
            source = self._membership[fish] if self._step is not None else None
            cohorts[source, target].append(fish)

        self._pending = self._transitions(groups.step, before, sizes, identity, cohorts)
        self._step = groups.step
        self._membership = membership
        self._cohorts = cohorts
        return assessed

    def finish(self) -> tuple[StructuralEvent, ...]:
        """Return final-sample candidates whose persistence cannot be assessed.

        :return: Unverified events, in detection order.
        """
        return tuple(self._pending)

    def _transitions(
        self,
        step: int,
        before: Counter[int],
        after: Counter[int],
        identity: GroupIdentity,
        cohorts: _Cohorts,
    ) -> list[StructuralEvent]:
        """Classify lifecycle, lineage and fish transitions at the current sample.

        :param step: First simulation step showing these changes.
        :param before: Group sizes at the preceding observation.
        :param after: Group sizes at the current observation.
        :param identity: Tracker evidence connecting both observations.
        :param cohorts: Fish indices grouped by old and new identity.
        :return: Raw events in deterministic order.
        """
        # Compare the IDs present at both samples. A newly seen ID gives a
        # formation candidate, and an ID that disappears gives a dissolution
        # candidate. The same change can also produce a merger or split.
        formed: dict[int, list[int]] = defaultdict(list)
        dissolved: dict[int, list[int]] = defaultdict(list)
        for (source, target), fish in cohorts.items():
            if target is not None and target not in before:
                formed[target].extend(fish)

            if source is not None and source not in after:
                dissolved[source].extend(fish)

        events = []
        for group_id, fish in sorted(formed.items()):
            events.append(
                self._event(
                    StructuralEventType.FORMATION,
                    step,
                    (),
                    (EventGroup(group_id, after[group_id]),),
                    tuple(fish),
                )
            )

        for group_id, fish in sorted(dissolved.items()):
            events.append(
                self._event(
                    StructuralEventType.DISSOLUTION,
                    step,
                    (EventGroup(group_id, before[group_id]),),
                    (),
                    tuple(fish),
                )
            )

        # Each overlap connects one earlier group to one current group and
        # counts the fish they share. A single shared fish is too few to count
        # towards either a merger or a split.
        incoming: dict[int, list[MembershipOverlap]] = defaultdict(list)
        outgoing: dict[int, list[MembershipOverlap]] = defaultdict(list)
        for edge in identity.overlaps:
            if edge.shared_fish < _MINIMUM_LINEAGE_FISH:
                continue

            source, target = edge.predecessor_id, edge.successor_id

            # For a merger, collect links by current group. Fish that stayed
            # under the same ID qualify. A donor with a different ID must have
            # disappeared and sent at least half of its former members here.
            if source == target or (
                source not in after
                and edge.shared_fish >= _MINIMUM_LINEAGE_FRACTION * before[source]
            ):
                incoming[target].append(edge)

            # For a split, collect links by earlier group. Fish that kept the
            # original ID qualify. A group with a new ID must have received
            # at least half of its current members from the earlier group.
            if source == target or (
                target not in before
                and edge.shared_fish >= _MINIMUM_LINEAGE_FRACTION * after[target]
            ):
                outgoing[source].append(edge)

        # A merger needs two qualifying sources for the same current group.
        # A split needs two qualifying destinations from the same earlier group.
        for kind, branches in (
            (StructuralEventType.MERGER, incoming),
            (StructuralEventType.SPLIT, outgoing),
        ):
            for _, edges in sorted(branches.items()):
                if len(edges) < 2:
                    continue

                sources = sorted({edge.predecessor_id for edge in edges})
                targets = sorted({edge.successor_id for edge in edges})
                fish = tuple(
                    fish
                    for edge in edges
                    for fish in cohorts[edge.predecessor_id, edge.successor_id]
                )
                events.append(
                    self._event(
                        kind,
                        step,
                        tuple(EventGroup(source, before[source]) for source in sources),
                        tuple(EventGroup(target, after[target]) for target in targets),
                        fish,
                        tuple(edges),
                    )
                )

        # The first sample can show groups already present, but there is no
        # preceding sample from which to infer individual movements.
        if self._step is None:
            return events

        # Record departures, arrivals and transfers independently of any
        # group-level events. Fish changing between the same pair share an event.
        for (source, target), members in cohorts.items():
            if source == target:
                continue

            kind = StructuralEventType.TRANSFER
            if source is None:
                kind = StructuralEventType.ARRIVAL
            elif target is None:
                kind = StructuralEventType.DEPARTURE

            events.append(
                self._event(
                    kind,
                    step,
                    (EventGroup(source, before[source]),) if source is not None else (),
                    (EventGroup(target, after[target]),) if target is not None else (),
                    tuple(members),
                )
            )

        return events

    def _event(
        self,
        kind: StructuralEventType,
        step: int,
        before: tuple[EventGroup, ...],
        after: tuple[EventGroup, ...],
        fish: tuple[int, ...],
        lineage: tuple[MembershipOverlap, ...] = (),
    ) -> StructuralEvent:
        """Assign a stable ID to a raw event and save its evidence.

        :param kind: Classification of the transition.
        :param step: Recorded step at which the transition is first seen.
        :param before: Participating prior groups and their sizes.
        :param after: Participating successor groups and their sizes.
        :param fish: Participating individuals in recording index order.
        :param lineage: Observed predecessor-successor links, where applicable.
        :return: Event whose persistence has yet to be checked.
        """
        event = StructuralEvent(
            self._next_id,
            kind,
            step,
            step * self._time_step,
            self._step,
            before,
            after,
            tuple(sorted(fish)),
            lineage,
        )
        self._next_id += 1
        return event

    def _assess(
        self,
        event: StructuralEvent,
        step: int,
        membership: _Membership,
        sizes: Counter[int],
        new_groups: set[int],
    ) -> StructuralEvent:
        """Check whether the observed change persists at the following sample.

        :param event: Candidate from the previous sample.
        :param step: Follow-up sample's simulation step.
        :param membership: Follow-up group ID of each fish.
        :param sizes: Active group IDs and sizes at the follow-up.
        :param new_groups: IDs first seen at the follow-up.
        :return: Event with its status and any persistent fish subset.
        """
        persistent_fish = ()
        if event.kind is StructuralEventType.FORMATION:
            # At least two of the founding members must still be in the group.
            target = event.after[0].group_id
            persists = (
                sum(membership[fish] == target for fish in event.fish_indices)
                >= _MINIMUM_LINEAGE_FISH
            )
        elif event.kind is StructuralEventType.DISSOLUTION:
            # A retired ID is never reused. Look for the same fish regrouping
            # under a fresh ID. The regrouped fish must number at least two
            # and make up at least half of both the old and the new group.
            regrouped = Counter(
                group_id
                for fish in event.fish_indices
                if (group_id := membership[fish]) is not None and group_id in new_groups
            )
            persists = not any(
                count
                >= max(
                    _MINIMUM_LINEAGE_FISH,
                    _MINIMUM_LINEAGE_FRACTION * event.before[0].size,
                    _MINIMUM_LINEAGE_FRACTION * sizes[group_id],
                )
                for group_id, count in regrouped.items()
            )
        elif event.lineage:
            # Check each merger or split link separately. At least two fish
            # and at least half of the original shared fish must still be
            # in that link's destination group.
            persists = all(
                sum(
                    membership[fish] == edge.successor_id
                    for fish in self._cohorts[edge.predecessor_id, edge.successor_id]
                )
                >= max(
                    _MINIMUM_LINEAGE_FISH,
                    _MINIMUM_LINEAGE_FRACTION * edge.shared_fish,
                )
                for edge in event.lineage
            )
        else:
            # A movement persists if any fish still has the destination
            # membership. For a departure, that means remaining ungrouped.
            target = event.after[0].group_id if event.after else None
            persistent_fish = tuple(
                fish for fish in event.fish_indices if membership[fish] == target
            )
            persists = bool(persistent_fish)

        return replace(
            event,
            status=EventStatus.CONFIRMED if persists else EventStatus.TRANSIENT,
            check_step=step,
            persistent_fish_indices=persistent_fish,
        )
