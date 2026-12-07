"""Select observable neighbour movements for the P5 escape response."""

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
