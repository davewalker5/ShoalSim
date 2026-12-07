"""Return escape swimming speeds to baseline after cues subside."""

from fractions import Fraction
from math import ceil

import numpy as np
from numpy.typing import NDArray

from shoalsim.model.configuration import Configuration
from shoalsim.model.state import FloatArray


class EscapeRecovery:
    """Track each fish's most recent escape speed and when it was used."""

    def __init__(self, config: Configuration) -> None:
        """Initialise fish at normal speed with no residual boost.

        :param config: Population, normal speed and positive recovery time in seconds.
        """
        self._normal_speed = config.speed
        duration_in_steps = Fraction(str(config.escape_recovery_timescale)) / Fraction(
            str(config.time_step)
        )
        self._duration_in_steps = float(duration_in_steps)
        self._recovery_steps = ceil(duration_in_steps)
        self._last_response = np.zeros(config.population, dtype=np.intp)
        self._last_escape_speed = np.full(config.population, config.speed, dtype=float)

    def speeds(
        self, responding: NDArray[np.bool_], accelerated: FloatArray, step: int
    ) -> FloatArray:
        """Continue an escape response or decay its residual boost linearly.

        :param responding: Fish with direct detection or a ready social cue.
        :param accelerated: Capped speeds in BL/s for fish still responding.
        :param step: Completed steps before the new movement is applied.
        :return: Swimming speeds in BL/s for the next movement.
        """
        # A renewed response ends recovery. Save the new speed so that the
        # next recovery starts from the speed the fish actually reached.
        self._last_response[responding] = step
        self._last_escape_speed[responding] = accelerated[responding]

        # Use the original boost throughout this recovery. The first movement
        # without a cue loses one step's share. Clamp at normal speed on the
        # first step that reaches the configured duration.
        elapsed = step - self._last_response
        remaining = np.where(
            elapsed < self._recovery_steps, 1 - elapsed / self._duration_in_steps, 0
        )
        boost = self._last_escape_speed - self._normal_speed
        recovered = self._normal_speed + boost * remaining
        return np.where(responding, accelerated, recovered)
