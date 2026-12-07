"""Synchronous three-zone simulation in Cartesian body-length coordinates."""

from math import tau

import numpy as np
from numpy.typing import NDArray

from shoalsim.model.configuration import Boundary, Configuration, Headings
from shoalsim.model.predator import avoidance_steering, predator_offsets
from shoalsim.model.pursuit import Pursuit
from shoalsim.model.recovery import EscapeRecovery
from shoalsim.model.social_response import SocialReaction, social_targets
from shoalsim.model.state import FloatArray as FloatArray
from shoalsim.model.state import PredatorState
from shoalsim.model.state import Snapshot as Snapshot

BoolArray = NDArray[np.bool_]
DIRECTION_TOLERANCE = 1e-12


def _unit_vectors(vectors: FloatArray) -> FloatArray:
    """
    Normalise the final axis while preserving zero vectors.

    :param vectors: Cartesian vectors.
    :return: Unit vectors, with negligible inputs mapped to zero.
    """
    # Opposing steering influences can nearly cancel. Leave those vectors
    # at zero so rounding cannot turn a tiny remainder into a full direction.
    lengths = np.hypot(vectors[..., 0], vectors[..., 1])[..., None]
    return np.divide(
        vectors,
        lengths,
        out=np.zeros_like(vectors),
        where=lengths > DIRECTION_TOLERANCE,
    )


class Simulation:
    """Own the seeded random stream and replace the snapshot on each step."""

    def __init__(
        self,
        config: Configuration,
        *,
        positions: FloatArray | None = None,
        headings: FloatArray | None = None,
    ) -> None:
        """
        Initialise random positions and random or east-facing headings.

        :param config: Validated run settings.
        :param positions: Optional controlled initial positions in BL.
        :param headings: Optional controlled initial headings in radians.
        :raises ValueError: A supplied array has invalid shape, values or coordinates.
        """
        self.config = config
        self._size = np.array([config.width, config.height])
        self._random = np.random.default_rng(config.seed)

        # Spread fish uniformly across the domain when no positions are supplied.
        if positions is None:
            positions = self._random.random((config.population, 2)) * self._size
        else:
            positions = np.array(positions, dtype=float, copy=True)

        # Aligned fish face right. Random headings give every direction an equal chance.
        if headings is None:
            headings = np.zeros(config.population)
            if config.headings is Headings.RANDOM:
                headings = self._random.uniform(-np.pi, np.pi, config.population)
        else:
            headings = np.array(headings, dtype=float, copy=True)

        if positions.shape != (config.population, 2) or not np.all(
            np.isfinite(positions)
        ):
            raise ValueError(
                "Positions must contain one finite coordinate pair per fish."
            )

        if headings.shape != (config.population,) or not np.all(np.isfinite(headings)):
            raise ValueError("Headings must contain one finite angle per fish.")

        if np.any(positions < 0) or np.any(positions > self._size):
            raise ValueError("Initial positions must lie within the domain.")

        if config.boundary is Boundary.PERIODIC:
            positions = self._wrap(positions)

        self._pursuit = Pursuit(config) if config.predator_enabled else None
        predator = self._pursuit.initial if self._pursuit is not None else None

        speeds = (
            np.full(config.population, config.speed, dtype=float)
            if config.escape_speed_enabled
            else None
        )

        self._recovery = (
            EscapeRecovery(config)
            if config.escape_speed_enabled and config.escape_recovery_timescale > 0
            else None
        )
        self._last_turn_rates: FloatArray | None = None
        self._social_reaction = (
            SocialReaction(config)
            if config.social_response_enabled and config.social_reaction_latency > 0
            else None
        )

        # Store headings in radians from minus pi up to, but excluding, plus pi.
        self._snapshot = self._freeze(
            positions, (headings + np.pi) % tau - np.pi, 0, predator, speeds
        )

    @property
    def snapshot(self) -> Snapshot:
        """
        Expose the current state without modifying earlier snapshots.

        :return: Current read-only snapshot.
        """
        return self._snapshot

    @staticmethod
    def _freeze(
        positions: FloatArray,
        headings: FloatArray,
        step: int,
        predator: PredatorState | None,
        speeds: FloatArray | None,
    ) -> Snapshot:
        """
        Mark arrays read-only before publishing the state.

        :param positions: Owned position array.
        :param headings: Owned heading array.
        :param step: Completed step count.
        :param predator: Pursuing predator pose at the same step, if active.
        :param speeds: Owned per-fish speed array in BL/s, if escape speed is active.
        :return: Coherent snapshot.
        """
        # Every fish reads the same positions and headings when choosing how to steer.
        positions.setflags(write=False)
        headings.setflags(write=False)
        if speeds is not None:
            speeds.setflags(write=False)

        return Snapshot(positions, headings, step, predator, speeds)

    def _visible(self, bearings: FloatArray, directions: FloatArray) -> BoolArray:
        """
        Determine which neighbours fall in each fish's symmetric field of view.

        :param bearings: Unit displacement from observer to neighbour.
        :param directions: Unit heading of each observer.
        :return: Observer-by-neighbour visibility mask.
        """
        if self.config.field_of_view == 360:
            return np.ones(bearings.shape[:2], dtype=bool)

        # Orientation and attraction use a viewing cone centred on the fish's heading.
        # Compare the bearing with the edge of the cone, allowing for rounding error.
        alignment = np.einsum("ijk,ik->ij", bearings, directions)
        threshold = np.cos(np.deg2rad(self.config.field_of_view / 2))
        return alignment >= threshold - DIRECTION_TOLERANCE

    def _desired_directions(
        self, directions: FloatArray, detected: BoolArray | None
    ) -> tuple[FloatArray, BoolArray | None]:
        """
        Combine schooling and escape steering using the current snapshot.

        :param directions: Current Cartesian unit headings.
        :param detected: Fish in direct detection range, if speed boosts are active.
        :return: Desired headings and the mask of fish copying a social cue, if any.
        """
        config = self.config
        positions = self.snapshot.positions

        # Find the displacement from each fish to every other fish.
        offsets = positions[None, :, :] - positions[:, None, :]

        # In a periodic domain, a neighbour across an edge may be closer than it
        # appears on screen. Use the shortest displacement across the wrapped domain.
        if config.boundary is Boundary.PERIODIC:
            offsets -= self._size * np.rint(offsets / self._size)

        # Exclude the fish itself. Neighbours at nearly the same position have no
        # reliable direction, so give them a zero bearing.
        distances = np.hypot(offsets[..., 0], offsets[..., 1])
        np.fill_diagonal(distances, np.inf)
        bearings = np.divide(
            offsets,
            distances[..., None],
            out=np.zeros_like(offsets),
            where=distances[..., None] > DIRECTION_TOLERANCE,
        )

        # Assign each neighbour to at most one zone. Repulsion considers neighbours
        # in every direction. Orientation and attraction use only visible neighbours.
        repel = (distances <= config.repulsion_radius) & (config.repulsion_radius > 0)
        visible = self._visible(bearings, directions)
        orient = (
            visible
            & (distances > config.repulsion_radius)
            & (distances <= config.orientation_radius)
        )
        attract = (
            visible
            & (distances > config.orientation_radius)
            & (distances <= config.attraction_radius)
        )

        # Repulsion steers away from close neighbours. Orientation aligns with the
        # headings of visible neighbours in its zone. Attraction steers towards the
        # positions of visible neighbours in its zone. Give orientation and attraction
        # equal weight when both produce a direction.
        repulsion = -np.einsum("ij,ijk->ik", repel, bearings)
        orientation = _unit_vectors(orient @ directions)
        attraction = _unit_vectors(np.einsum("ij,ijk->ik", attract, bearings))

        # Within the shoaling rules, a neighbour in the repulsion zone gives repulsion
        # priority even if opposing repulsion directions cancel. Otherwise combine
        # orientation and attraction.
        preference = np.where(
            repel.any(axis=1)[:, None], repulsion, orientation + attraction
        )

        # P1 detects the predator within each fish's own radius in any direction.
        # P2 steers away from it, using the current heading at coincidence.
        # P3 gives closer predators more weight and gives zero weight at and
        # beyond the detection radius. Add this influence to the shoaling
        # preference before choosing a heading so the weights can compete.
        predator = self.snapshot.predator
        if predator is not None and config.predator_avoidance_weight > 0:
            preference += avoidance_steering(
                config,
                positions,
                directions,
                predator.position,
            )

        # P5 copies one visible neighbour's direction. Fish that detect the
        # predator themselves keep their direct response.
        copying = None
        if config.social_response_enabled and self._last_turn_rates is not None:
            speeds = self.snapshot.speeds
            assert speeds is not None and detected is not None
            targets = social_targets(
                config, distances, visible, speeds, self._last_turn_rates
            )
            targets[detected] = -1

            # P6 waits for the current cue to persist. Direct detection clears
            # the pending cue so the fish can respond to the predator at once.
            reaction = self._social_reaction
            copying = (
                targets >= 0
                if reaction is None
                else reaction.ready(targets, self.snapshot.step)
            )
            preference[copying] += (
                config.social_response_strength * directions[targets[copying]]
            )

        # Keep the current heading if there is no clear steering preference.
        desired = _unit_vectors(preference)
        return np.where(desired.any(axis=1)[:, None], desired, directions), copying

    def _wrap(self, positions: FloatArray) -> FloatArray:
        """
        Wrap Cartesian coordinates into the half-open periodic domain.

        :param positions: Unwrapped agent positions in BL.
        :return: Wrapped positions in BL.
        """
        # Wrap fish to the opposite edge. If rounding places a fish at the far edge,
        # use the equivalent coordinate at the near edge.
        wrapped = positions % self._size
        return np.where(wrapped >= self._size, 0, wrapped)

    def _direct_detection(self) -> BoolArray | None:
        """Find direct detections when escape speed is active.

        :return: Fish strictly inside detection range, or None at constant speed.
        """
        if self.snapshot.speeds is None:
            return None

        predator = self.snapshot.predator
        assert predator is not None

        # P4 uses the same distance as direct avoidance. A fish at the edge
        # of the detection radius receives no direct speed boost.
        offsets = predator_offsets(
            self.config, self.snapshot.positions, predator.position
        )
        return (
            np.hypot(offsets[:, 0], offsets[:, 1])
            < self.config.predator_detection_radius
        )

    def _next_speeds(
        self, detected: BoolArray | None, copying: BoolArray | None
    ) -> FloatArray | None:
        """Choose swimming speeds for escape responses and recovery.

        :param detected: Fish currently detecting the predator.
        :param copying: Fish currently responding to neighbours' movements.
        :return: Swimming speeds in BL/s, or None for constant-speed movement.
        """
        if detected is None:
            return None

        config = self.config
        current = self.snapshot.speeds
        assert current is not None

        # Direct and social responses use the same acceleration and speed cap.
        responding = detected if copying is None else detected | copying
        accelerated = np.minimum(
            current + config.escape_acceleration * config.time_step, config.escape_speed
        )
        # P7 starts when neither cue drives an escape response. Zero recovery
        # time keeps the immediate return to normal speed from earlier stages.
        if self._recovery is not None:
            return self._recovery.speeds(responding, accelerated, self.snapshot.step)

        return np.where(responding, accelerated, config.speed)

    def _move(
        self, headings: FloatArray, speeds: FloatArray | None
    ) -> tuple[FloatArray, FloatArray]:
        """
        Translate the agents and resolve periodic or specular wall crossings.

        :param headings: Steering-limited angles in radians.
        :param speeds: Per-fish speeds in BL/s, or None for normal swimming speed.
        :return: Updated positions and post-boundary headings.
        """
        # Swim along the new heading at the speed chosen for this step.
        velocities = np.column_stack((np.cos(headings), np.sin(headings)))
        speed = self.config.speed if speeds is None else speeds[:, None]
        positions = self.snapshot.positions + velocities * (
            speed * self.config.time_step
        )
        if self.config.boundary is Boundary.PERIODIC:
            return self._wrap(positions), headings

        # Fold the remaining travel back into the domain at each wall. A long step
        # can cross several walls.
        folded = positions % (2 * self._size)
        reflect = folded > self._size

        # A fish that reaches a wall exactly bounces if it is heading out of the domain.
        reflect |= (folded == self._size) & (velocities > 0)
        reflect |= (folded == 0) & (velocities < 0)
        positions = np.minimum(folded, 2 * self._size - folded)

        # A bounce reverses the part of the heading perpendicular to the wall.
        # Stationary fish keep their headings.
        if self.config.speed > 0:
            velocities[reflect] *= -1
            headings = np.arctan2(velocities[:, 1], velocities[:, 0])

        return positions, headings

    def advance(self) -> Snapshot:
        """
        Advance exactly one model step and publish its synchronous result.

        :return: New read-only snapshot.
        """
        config = self.config
        headings = self.snapshot.headings

        # Find the turn from each fish's current heading to its preferred heading.
        directions = np.column_stack((np.cos(headings), np.sin(headings)))
        detected = self._direct_detection()
        desired, copying = self._desired_directions(directions, detected)
        delta = np.arctan2(desired[:, 1], desired[:, 0]) - headings

        # Add independent Gaussian noise to each fish's turn. Its standard deviation
        # scales with the square root of the time step. Then take the shortest turn.
        deviation = np.deg2rad(config.noise) * np.sqrt(config.time_step)
        delta += self._random.normal(0, deviation, config.population)
        delta = (delta + np.pi) % tau - np.pi

        # Limit the turn by how far the fish can rotate in one step, then let it swim.
        # Shoaling, direct avoidance and social copying share this limit.
        limit = np.deg2rad(config.turn_rate) * config.time_step
        headings = headings + np.clip(delta, -limit, limit)
        speeds = self._next_speeds(detected, copying)
        positions, headings = self._move(headings, speeds)

        # Both sides respond to the same start-of-step snapshot.
        predator = self.snapshot.predator
        if self._pursuit is not None:
            assert predator is not None
            predator = self._pursuit.advance(self.snapshot, predator)

        # Remember the turn visible between completed steps for the next
        # social response, including changes caused by wall reflections.
        if config.social_response_enabled:
            change = (headings - self.snapshot.headings + np.pi) % tau - np.pi
            self._last_turn_rates = np.rad2deg(np.abs(change)) / config.time_step

        # Publish the new predator and fish poses together.
        self._snapshot = self._freeze(
            positions,
            (headings + np.pi) % tau - np.pi,
            self.snapshot.step + 1,
            predator,
            speeds,
        )
        return self._snapshot
