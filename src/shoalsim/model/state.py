"""Snapshot representation shared by simulation, recording and measurement."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class PredatorState:
    """Pursuit position in BL and heading in counterclockwise radians from +X."""

    position: tuple[float, float]
    heading: float


@dataclass(frozen=True)
class Snapshot:
    """Fish positions in BL, headings in radians and optional speeds in BL/s."""

    positions: FloatArray
    headings: FloatArray
    step: int
    predator: PredatorState | None = None
    speeds: FloatArray | None = None
