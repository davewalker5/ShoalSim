"""Inputs and full-precision results for the experiment summary."""

from dataclasses import dataclass
from pathlib import Path

from shoalsim.persistence.analysis_preset import AnalysisPreset
from shoalsim.persistence.preset import Preset

DEFAULT_THRESHOLD = 120.0
DEFAULT_WORKBOOK = "analysis.xlsx"
SUMMARY_METRICS = (
    ("polarisation", "Polarisation"),
    ("rotational_order", "Rotational Order"),
    ("mean_nearest_neighbour_distance", "Nearest Neighbour Distance"),
)

Number = int | float
Setting = str | int | float | bool | None
Statistics = tuple[float, Number, Number, float]


@dataclass(frozen=True)
class RunInput:
    """Source presets and eligible group-weighted observations for one run."""

    folder: Path
    workbook: Path
    simulation: Preset
    analysis: AnalysisPreset
    schema_version: int
    metrics_version: int | None
    first_time: Number
    last_time: Number
    sample_interval: float | None
    observations: tuple[tuple[Number, ...], ...]
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class ExperimentInput:
    """Numerically ordered run inputs and evidence about experimental settings."""

    threshold: float
    runs: tuple[RunInput, ...]
    common_settings: dict[str, Setting]
    differing_settings: dict[str, tuple[Setting, ...]]


@dataclass(frozen=True)
class SummaryRow:
    """A per-run statistic and its equally weighted distribution across runs."""

    label: str
    values: tuple[Number, ...]
    across_runs: Statistics


@dataclass(frozen=True)
class ExperimentSummary:
    """Summary rows with their input provenance and comparison context."""

    experiment: ExperimentInput
    rows: tuple[SummaryRow, ...]
