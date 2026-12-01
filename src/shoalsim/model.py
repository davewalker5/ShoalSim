"""Synchronous three-zone simulation in Cartesian body-length coordinates."""

from dataclasses import dataclass
from math import tau

import numpy as np
from numpy.typing import NDArray

from shoalsim.configuration import Boundary, Configuration, Headings

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
DIRECTION_TOLERANCE = 1e-12


@dataclass(frozen=True)
class Snapshot:
    """Read-only arrays of positions (BL) and headings (counterclockwise radians)."""

    positions: FloatArray
    headings: FloatArray
    step: int


def _unit_vectors(vectors: FloatArray) -> FloatArray:
    """
    Normalise the final axis while preserving zero vectors.

    :param vectors: Cartesian vectors.
    :return: Unit vectors, with negligible inputs mapped to zero.
    """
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

        # Set initial positions p_i(0) = (W * U_x, H * U_y), with independent
        # uniform samples U_x and U_y in [0, 1).
        if positions is None:
            positions = self._random.random((config.population, 2)) * self._size
        else:
            positions = np.array(positions, dtype=float, copy=True)

        # Aligned fish start at theta_i(0) = 0 (+x). Random headings sample
        # theta_i(0) uniformly over [-pi, pi).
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

        # Store angles in [-pi, pi) without changing their unit directions.
        self._snapshot = self._freeze(positions, (headings + np.pi) % tau - np.pi, 0)

    @property
    def snapshot(self) -> Snapshot:
        """
        Expose the current state without modifying earlier snapshots.

        :return: Current read-only snapshot.
        """

        # The steering equations read p_i(t) and theta_i(t) from the same step.
        return self._snapshot

    @staticmethod
    def _freeze(positions: FloatArray, headings: FloatArray, step: int) -> Snapshot:
        """
        Mark arrays read-only before publishing the state.

        :param positions: Owned position array.
        :param headings: Owned heading array.
        :param step: Completed step count.
        :return: Coherent snapshot.
        """

        # Keep the published state fixed so a synchronous update cannot mix
        # p_i(t + dt) from one fish with p_j(t) from another.
        positions.setflags(write=False)
        headings.setflags(write=False)
        return Snapshot(positions, headings, step)

    def _visible(self, bearings: FloatArray, directions: FloatArray) -> BoolArray:
        """
        Determine which neighbours fall in each fish's symmetric field of view.

        :param bearings: Unit displacement from observer to neighbour.
        :param directions: Unit heading of each observer.
        :return: Observer-by-neighbour visibility mask.
        """
        if self.config.field_of_view == 360:
            return np.ones(bearings.shape[:2], dtype=bool)

        # For a unit heading h_i and unit bearing b_ij, their dot product is
        # cos of the offset angle. Visibility requires h_i · b_ij >= cos(FOV/2),
        # allowing a small tolerance at the edge of the viewing cone.
        alignment = np.einsum("ijk,ik->ij", bearings, directions)
        threshold = np.cos(np.deg2rad(self.config.field_of_view / 2))
        return alignment >= threshold - DIRECTION_TOLERANCE

    def _desired_directions(self, directions: FloatArray) -> FloatArray:
        """
        Combine the three local rules using positions from the previous step.

        :param directions: Current Cartesian unit headings.
        :return: Desired unit headings, falling back to current headings on cancellation.
        """
        config = self.config
        positions = self.snapshot.positions

        # For observer i and neighbour j, the displacement is d_ij = p_j - p_i.
        offsets = positions[None, :, :] - positions[:, None, :]

        # Per axis of length L, use d - L * round(d/L) for the nearest
        # periodic image. Opposite displacements at half a box keep opposite signs.
        if config.boundary is Boundary.PERIODIC:
            offsets -= self._size * np.rint(offsets / self._size)

        # Distance is r_ij = ||d_ij|| and bearing is b_ij = d_ij / r_ij.
        # Infinite diagonal distances exclude self-interactions. Coincident
        # neighbours supply a zero bearing because their direction is undefined.
        distances = np.hypot(offsets[..., 0], offsets[..., 1])
        np.fill_diagonal(distances, np.inf)
        bearings = np.divide(
            offsets,
            distances[..., None],
            out=np.zeros_like(offsets),
            where=distances[..., None] > DIRECTION_TOLERANCE,
        )

        # The radii define disjoint bands: r <= R_rep, R_rep < r <= R_ori,
        # and R_ori < r <= R_att. Repulsion ignores the field of view.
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

        # Repulsion sums -b_ij over close fish. Alignment sums h_j and
        # attraction sums b_ij over their respective visible neighbours.
        # Normalise alignment and attraction separately so they have equal
        # weight when both are present.
        repulsion = -np.einsum("ij,ijk->ik", repel, bearings)
        orientation = _unit_vectors(orient @ directions)
        attraction = _unit_vectors(np.einsum("ij,ijk->ik", attract, bearings))

        # Use repulsion whenever its band is occupied. Otherwise use the sum
        # of the two unit resultants. A zero resultant retains h_i.
        desired = _unit_vectors(
            np.where(repel.any(axis=1)[:, None], repulsion, orientation + attraction)
        )
        return np.where(desired.any(axis=1)[:, None], desired, directions)

    def _wrap(self, positions: FloatArray) -> FloatArray:
        """
        Wrap Cartesian coordinates into the half-open periodic domain.

        :param positions: Unwrapped agent positions in BL.
        :return: Wrapped positions in BL.
        """

        # Map each coordinate to x mod L in [0, L). Floating-point rounding
        # can put a tiny negative input at L, which represents the same point as 0.
        wrapped = positions % self._size
        return np.where(wrapped >= self._size, 0, wrapped)

    def _move(self, headings: FloatArray) -> tuple[FloatArray, FloatArray]:
        """
        Translate the agents and resolve periodic or specular wall crossings.

        :param headings: Steering-limited angles in radians.
        :return: Updated positions and post-boundary headings.
        """

        # Advance the position by p_new = p_old + speed * dt * h_new,
        # where h_new = (cos(theta_new), sin(theta_new)).
        velocities = np.column_stack((np.cos(headings), np.sin(headings)))
        positions = self.snapshot.positions + velocities * (
            self.config.speed * self.config.time_step
        )
        if self.config.boundary is Boundary.PERIODIC:
            return self._wrap(positions), headings

        # For each axis, q = x_new mod (2L) and x_final = min(q, 2L - q).
        # The triangular fold represents repeated specular wall reflections.
        folded = positions % (2 * self._size)
        reflect = folded > self._size

        # At q = 0 or L, use the direction of travel to decide whether the
        # step arrives at the fold with an outward-pointing heading.
        reflect |= (folded == self._size) & (velocities > 0)
        reflect |= (folded == 0) & (velocities < 0)
        positions = np.minimum(folded, 2 * self._size - folded)

        # A specular bounce negates each reflected normal component. Recover
        # theta_final with atan2 only if the fish travelled during this step.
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

        # Express the current heading as h_i = (cos(theta_i), sin(theta_i)).
        # The target turn is atan2(h_desired_y, h_desired_x) - theta_i.
        directions = np.column_stack((np.cos(headings), np.sin(headings)))
        desired = self._desired_directions(directions)
        delta = np.arctan2(desired[:, 1], desired[:, 0]) - headings

        # Add Gaussian angular noise with standard deviation sigma * sqrt(dt)
        # and wrap the resulting turn into [-pi, pi) to take the shortest arc.
        deviation = np.deg2rad(config.noise) * np.sqrt(config.time_step)
        delta += self._random.normal(0, deviation, config.population)
        delta = (delta + np.pi) % tau - np.pi

        # Integrate the steering limit: |delta_theta| <= omega_max * dt.
        # Apply the limited turn before translating the fish.
        limit = np.deg2rad(config.turn_rate) * config.time_step
        headings = headings + np.clip(delta, -limit, limit)
        positions, headings = self._move(headings)

        # Publish p_i(t + dt) and the wrapped theta_i(t + dt) together after
        # all fish have completed the synchronous update.
        self._snapshot = self._freeze(
            positions, (headings + np.pi) % tau - np.pi, self.snapshot.step + 1
        )
        return self._snapshot
