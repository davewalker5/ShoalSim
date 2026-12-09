"""Track multi-fish groups across successive recorded observations.

Spatial analysis supplies the groups at each observation. The tracker uses each
fish's stable index in the recording to count how many members the current and
previous groups share. These counts guide which group keeps an existing ID when
membership changes, including during splits and mergers.

Only groups with at least two fish receive IDs. Each previous group can pass
its ID to at most one successor. Groups that inherit no ID receive a fresh one,
and IDs that disappear are retired for the rest of the run. The tracker also
reports every observed membership overlap, including contributions from groups
whose IDs retire, so later analysis can reconstruct how membership changed.
"""

from collections import Counter
from dataclasses import dataclass

from shoalsim.model.spatial import SpatialGroups, SpatialGroupSettings


@dataclass(frozen=True)
class MembershipOverlap:
    """Evidence connecting a previous group to a current group."""

    predecessor_id: int
    successor_id: int
    shared_fish: int


@dataclass(frozen=True)
class GroupIdentity:
    """Run-local IDs aligned with spatial components, and raw lineage evidence."""

    ids: tuple[int | None, ...]
    overlaps: tuple[MembershipOverlap, ...]


class GroupIdentityTracker:
    """Assign one persistent identity per detected group in a chronological run."""

    def __init__(self) -> None:
        """Start with no groups or allocated identifiers."""
        self._next_id = 0
        self._step = -1
        self._fish_groups: tuple[int | None, ...] = ()
        self._sizes: Counter[int] = Counter()
        self._settings: SpatialGroupSettings | None = None

    def observe(self, groups: SpatialGroups) -> GroupIdentity:
        """Resolve identity at the next recorded observation.

        :param groups: Connectivity with fish indexed in stable recording order.
        :return: Persistent IDs and all multi-fish membership overlaps.
        :raises ValueError: Observations are out of order or use different settings
            or fish counts.
        """
        if groups.step <= self._step:
            raise ValueError("Group observations must be in increasing step order.")

        if self._settings is not None and (
            self._settings != groups.settings
            or len(self._fish_groups) != len(groups.membership)
        ):
            raise ValueError(
                "Group observations must use fixed settings and fish count."
            )

        # Compare against the immediately preceding observation. A group that
        # disappears for even one observation loses its claim to its old ID.
        overlaps = self._membership_overlaps(groups)
        continuations = self._continuations(groups, overlaps)
        ids: list[int | None] = [None] * len(groups.components)
        lineage = []

        # Only multi-fish components appear in the overlap table. A new
        # group or a fragment that did not inherit an ID gets the next ID.
        for component, contributors in overlaps.items():
            group_id = continuations.get(component)
            if group_id is None:
                group_id = self._next_id
                self._next_id += 1

            ids[component] = group_id

            # Keep every contribution as evidence, even when the successor
            # inherits just one contributor's ID.
            lineage.extend(
                MembershipOverlap(predecessor, group_id, shared)
                for predecessor, shared in sorted(contributors.items())
            )

        # Save the current ID of each fish for the next comparison. Isolated
        # fish have no group ID, and retired groups drop out of these counts.
        self._fish_groups = tuple(ids[component] for component in groups.membership)
        self._sizes = Counter(
            group_id for group_id in self._fish_groups if group_id is not None
        )
        self._step = groups.step
        self._settings = groups.settings
        return GroupIdentity(tuple(ids), tuple(lineage))

    def _membership_overlaps(self, groups: SpatialGroups) -> dict[int, Counter[int]]:
        """Count fish shared between consecutive multi-fish groups.

        :param groups: Spatial components at the current observation.
        :return: Previous group counts keyed by current multi-fish component.
        """
        # Use the fish's recording index to look up its previous group. An
        # isolated fish contributes no overlap, and every group starts with
        # an empty overlap count at the first observation.
        return {
            component: Counter(
                group_id
                for fish in members
                if self._fish_groups
                and (group_id := self._fish_groups[fish]) is not None
            )
            for component, members in enumerate(groups.components)
            if len(members) >= 2
        }

    def _continuations(
        self, groups: SpatialGroups, overlaps: dict[int, Counter[int]]
    ) -> dict[int, int]:
        """Choose a single successor per predecessor and resolve competing claims.

        :param groups: Current spatial components and their membership.
        :param overlaps: Previous group contributions to current components.
        :return: Surviving identifiers keyed by current component.
        """
        choices: dict[int, tuple[tuple[bool, int, int, int], int]] = {}
        for component, contributors in overlaps.items():
            if not contributors:
                continue

            # The main contributor supplied the most fish to this group.
            # Break ties by previous group size, then by the oldest ID.
            primary = max(
                contributors,
                key=lambda group_id: (
                    contributors[group_id],
                    self._sizes[group_id],
                    -group_id,
                ),
            )
            size = len(groups.components[component])
            for group_id, shared in contributors.items():
                # A previous group favours successors where it is the main
                # contributor and claims the largest of those. This keeps a transfer
                # into an established group from pulling the donor's ID away.
                # If it is the main contributor nowhere, it claims the group
                # that received most of its fish. Break remaining ties by the
                # other size measure, then by the lowest fish index.
                rank = (
                    group_id == primary,
                    size if group_id == primary else shared,
                    shared if group_id == primary else size,
                    -component,
                )
                if group_id not in choices or rank > choices[group_id][0]:
                    choices[group_id] = (rank, component)

        # If several predecessors claim the same successor, the largest
        # previous group wins. Later entries overwrite earlier ones, so visit
        # smaller groups first and newer IDs first among equal-sized groups.
        return {
            choices[group_id][1]: group_id
            for group_id in sorted(
                choices, key=lambda group_id: (self._sizes[group_id], -group_id)
            )
        }
