"""Represent observations, interpretations and proposed follow-up separately."""

from dataclasses import dataclass

ENGINE_VERSION = 2
MATERIAL_ORDER_DIFFERENCE = 0.10
SIMILAR_RUN_MEANS = 0.05

VALIDITY = "Validity of Results"
AGGREGATION = "Spatial Aggregation"
EMERGENCE = "Emergence and Establishment"
STABILITY = "Behavioural Stability"
DYNAMICS = "Group Dynamics"
CHARACTERISTICS = "Overall Behavioural Characteristics"
BASES = "Comparison of Measurement Bases"
TRAJECTORIES = "Recorded Trajectories"
SUMMARY = "Overall Interpretive Summary"

SECTIONS = (
    VALIDITY,
    AGGREGATION,
    EMERGENCE,
    STABILITY,
    DYNAMICS,
    CHARACTERISTICS,
    BASES,
    TRAJECTORIES,
    SUMMARY,
)


@dataclass(frozen=True)
class Investigation:
    """An actionable question tied to a recorded interval or comparison."""

    question: str
    priority: int = 2
    intervals: tuple[tuple[str, float, float], ...] = ()


@dataclass(frozen=True)
class Finding:
    """A versioned rule result, with evidence and qualified implications."""

    rule: str
    category: str
    scope: str
    observation: str
    interpretation: str
    source: str
    investigation: Investigation | None = None
    selection: str = ""
    run_id: str = ""
    metrics: tuple[float, ...] = ()
    metric_field: str = ""
    metric_basis: str = ""
    window: str = ""


def number(value: float | int | None) -> str:
    """Format reported evidence without rounding rule inputs.

    :param value: Source quantity or unavailable evidence.
    :return: Display value rounded to five decimal places.
    """
    return "unavailable" if value is None else f"{value:.5f}".rstrip("0").rstrip(".")


def level(value: float, high: float, low: float) -> str:
    """Classify a sampled order value against historical thresholds.

    :param value: Unitless order value.
    :param high: Inclusive establishment threshold.
    :param low: Exclusive loss threshold.
    :return: High, low or intermediate.
    """
    if value >= high:
        return "high"

    return "low" if value < low else "intermediate"
