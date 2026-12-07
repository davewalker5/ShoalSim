"""Select and time observable neighbour cues for the escape response."""

from fractions import Fraction
from math import ceil

import numpy as np
from numpy.typing import NDArray

from shoalsim.model.configuration import Configuration
from shoalsim.model.state import FloatArray


def social_targets(
    config: Configuration,
    distances: FloatArray,
    visible: NDArray[np.bool_],
    speeds: FloatArray,
    turn_rates: FloatArray,
) -> NDArray[np.intp]:
    """Choose the nearest visible cue for each fish.

    :param config: Normal speed, social thresholds and interaction range.
    :param distances: Boundary-aware fish-to-fish distances in BL.
    :param visible: Observer-by-neighbour field-of-view mask.
    :param speeds: Observed swimming speeds in BL/s from the last completed step.
    :param turn_rates: Observed unsigned heading changes in degrees per second.
    :return: Target fish indices, with minus one indicating no qualifying cue.
    """
    # P5 reads movement from the last completed step. A neighbour must swim
    # faster than normal and meet both the speed and turn thresholds.
    cues = (
        (speeds > config.speed)
        & (speeds >= config.speed * config.social_speed_threshold)
        & (turn_rates >= config.social_turn_threshold)
    )

    # Each fish can copy only neighbours in its field of view and within its
    # outer interaction radius, using distances that account for wrapping.
    eligible = visible & (distances <= config.attraction_radius) & cues[None, :]
    np.fill_diagonal(eligible, False)

    # Pick the nearest qualifying neighbour so conflicting cues do not cancel
    # each other. Equal distances favour the first fish in snapshot order.
    targets = np.argmin(np.where(eligible, distances, np.inf), axis=1)
    return np.where(eligible.any(axis=1), targets, -1)


class SocialReaction:
    """Track how long each fish has continuously selected the same social cue."""

    def __init__(self, config: Configuration) -> None:
        """Set the reaction delay and start without any pending cues.

        :param config: Population, time step and reaction latency in seconds.
        """
        # Round the requested latency up to a whole simulation step. Use the
        # decimal settings so rounding error cannot add an extra step.
        self._delay_steps = ceil(
            Fraction(str(config.social_reaction_latency))
            / Fraction(str(config.time_step))
        )
        self._targets = np.full(config.population, -1, dtype=np.intp)
        self._selected_since = np.zeros(config.population, dtype=np.intp)

    def ready(self, targets: NDArray[np.intp], step: int) -> NDArray[np.bool_]:
        """Return the fish whose currently selected cue has lasted long enough.

        :param targets: Selected neighbours, or minus one where copying is unavailable.
        :param step: Completed steps at the time the fish observe these cues.
        :return: Mask of fish ready to copy their selected neighbour.
        """
        # Start the clock again when a cue is lost or a different neighbour is
        # selected. A returning cue starts a new wait, even from the same fish.
        self._selected_since = np.where(
            targets != self._targets, step, self._selected_since
        )
        self._targets[:] = targets
        return (targets >= 0) & (step - self._selected_since >= self._delay_steps)
