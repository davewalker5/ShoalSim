"""Local target selection and movement for a pursuing predator."""

from fractions import Fraction
from math import atan2, ceil, cos, pi, radians, sin, tau

import numpy as np

from shoalsim.model.configuration import Configuration, Headings, PredatorMode
from shoalsim.model.predator import predator_offsets, resolve_predator_axis
from shoalsim.model.spatial import SpatialGroupSettings, identify_groups
from shoalsim.model.state import FloatArray, PredatorState, Snapshot


class Pursuit:
    """Track a target fish across the steps between target selections."""

    def __init__(self, config: Configuration) -> None:
        """Set up target selection and initialise a separately seeded heading.

        :param config: Applied chase and arena settings.
        """
        self._config = config

        # Choose a target on whole simulation steps. Round up so the predator
        # waits at least as long as the configured refresh interval.
        self._refresh_steps = ceil(
            Fraction(str(config.predator_chase_interval))
            / Fraction(str(config.time_step))
        )
        self._group_settings = SpatialGroupSettings(
            config.predator_chase_group_distance
        )
        self._target: int | None = None

        # Start facing right by default. A random start uses its own stream
        # so choosing a predator heading leaves the fish's random sequence intact.
        heading = 0.0
        if config.predator_chase_headings is Headings.RANDOM:
            random = np.random.default_rng(
                np.random.SeedSequence(config.seed).spawn(1)[0]
            )
            heading = float(random.uniform(-pi, pi))

        # Place the predator at the selected percentages of the arena. In a
        # wrapping arena a start at the far edge belongs at the opposite edge.
        x, _ = resolve_predator_axis(
            config.width * (config.predator_x_percent / 100),
            0.0,
            config.width,
            config.boundary,
        )
        y, _ = resolve_predator_axis(
            config.height * (config.predator_y_percent / 100),
            0.0,
            config.height,
            config.boundary,
        )
        self.initial = PredatorState((x, y), heading)

    def _select_target(self, snapshot: Snapshot, distances: FloatArray) -> int | None:
        """Pick the nearest member of the preferred detectable group.

        :param snapshot: Fish state at the start of this step.
        :param distances: Boundary-aware predator-to-fish distances in BL.
        :return: Stable fish index, or None when no fish are detectable.
        """
        # Detect fish in any direction, including those at the search radius.
        visible = np.flatnonzero(distances <= self._config.predator_chase_radius)
        if not visible.size:
            return None

        # Chase nearest group aims at the closest detected fish. A lone fish
        # can be the target because it counts as a group of one.
        if self._config.predator_mode is PredatorMode.NEAREST:
            return int(visible[np.argmin(distances[visible])])

        # Only detected fish can contribute to group size or connect two groups.
        local = Snapshot(
            snapshot.positions[visible], snapshot.headings[visible], snapshot.step
        )
        groups = identify_groups(local, self._config, self._group_settings)
        candidates = []
        for members in groups.components:
            indices = visible[list(members)]
            nearest = int(indices[np.argmin(distances[indices])])
            candidates.append((-len(members), distances[nearest], nearest))

        # Chase largest group favours more detected members, then a closer
        # target. Use the lowest fish index to break any remaining tie.
        return min(candidates)[2]

    def advance(self, snapshot: Snapshot, predator: PredatorState) -> PredatorState:
        """Steer and move using the fish positions at the start of the step.

        :param snapshot: Fish positions and completed step count.
        :param predator: Predator pose at the same step.
        :return: Predator pose after steering, swimming and boundary handling.
        """
        config = self._config

        # Read the fish and predator positions from the same step. In a wrapping
        # arena, a fish across the edge may be the closest target.
        offsets = predator_offsets(config, snapshot.positions, predator.position)
        distances = np.hypot(offsets[:, 0], offsets[:, 1])

        # Reconsider which fish to follow on a fixed schedule. Release a lost
        # target immediately and swim straight until the next selection.
        if snapshot.step % self._refresh_steps == 0:
            self._target = self._select_target(snapshot, distances)
        elif (
            self._target is not None
            and distances[self._target] > config.predator_chase_radius
        ):
            self._target = None

        # Take the shortest turn towards the target, up to the angle the
        # predator can turn in one step. A fish at the same position gives no
        # direction to turn towards.
        heading = predator.heading
        if self._target is not None and distances[self._target] > 0:
            offset_x, offset_y = offsets[self._target]
            turn = (atan2(offset_y, offset_x) - heading + pi) % tau - pi
            limit = radians(config.predator_chase_turn_rate) * config.time_step
            heading += max(-limit, min(limit, turn))

        # Swim along the new heading and apply the arena's wrap or wall bounce.
        speed = config.predator_chase_speed
        velocity_x = speed * cos(heading)
        velocity_y = speed * sin(heading)
        x, velocity_x = resolve_predator_axis(
            predator.position[0] + velocity_x * config.time_step,
            velocity_x,
            config.width,
            config.boundary,
        )
        y, velocity_y = resolve_predator_axis(
            predator.position[1] + velocity_y * config.time_step,
            velocity_y,
            config.height,
            config.boundary,
        )

        # After a wall bounce, face the direction of travel. At zero speed,
        # keep the heading chosen by the steering rule.
        if speed:
            heading = atan2(velocity_y, velocity_x)

        return PredatorState((x, y), (heading + pi) % tau - pi)
