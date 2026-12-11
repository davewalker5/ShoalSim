"""Source measurements and results for the legacy experiment summary."""

from dataclasses import dataclass
from pathlib import Path

from shoalsim.analysis.rotational_events import RotationalEventType, RotationalSettings
from shoalsim.analysis.structural_events import EventStatus, StructuralEventType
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
class Measurement:
    """A measurement identified by its field, weighting basis and units."""

    field: str
    label: str
    unit: str
    basis: str


@dataclass(frozen=True)
class MeasurementSeries:
    """Aligned observations in seconds with their original workbook coordinates."""

    measurement: Measurement
    sheet: str
    column: str
    times: tuple[Number, ...]
    rows: tuple[int, ...]
    values: tuple[Number | None, ...]


@dataclass(frozen=True)
class StructureSample:
    """Population structure at one recorded time, with its workbook row."""

    time_s: Number
    row: int
    population: int
    groups: int
    singletons: int
    largest_group: int


@dataclass(frozen=True)
class GroupOrderEvent:
    """Confirmed group rotation transition exported by the run analyser."""

    kind: RotationalEventType
    group: str
    onset_s: Number
    confirmation_s: float
    row: int


@dataclass(frozen=True)
class GroupOrderEvidence:
    """The recorded detector settings and its confirmed group transitions."""

    settings: RotationalSettings | None
    events: tuple[GroupOrderEvent, ...]
    sheet: str = "Event Timeline"


@dataclass(frozen=True)
class StructuralObservation:
    """A raw transition with run-local group labels and its persistence check."""

    kind: StructuralEventType
    status: EventStatus
    onset_s: Number
    check_s: Number | None
    before: tuple[str, ...]
    after: tuple[str, ...]
    fish: int
    persisted_fish: int | None
    initial: bool
    row: int


@dataclass(frozen=True)
class GroupSample:
    """Size and order of one persistent group, with exact workbook provenance."""

    group: str
    time_s: Number
    row: int
    fish: int
    polarisation: Number | None
    rotation: Number | None


@dataclass(frozen=True)
class RunInput:
    """Source presets, effective settings and workbook observations for one run."""

    folder: Path
    workbook: Path
    simulation: Preset
    analysis: AnalysisPreset
    schema_version: int
    metrics_version: int | None
    first_time: Number
    last_time: Number
    sample_interval: float | None
    series: tuple[MeasurementSeries, ...]
    metadata: dict[str, Setting]
    effective_settings: dict[str, Setting]
    warnings: tuple[str, ...]
    structure: tuple[StructureSample, ...] = ()
    group_order: GroupOrderEvidence | None = None
    structural_events: tuple[StructuralObservation, ...] | None = None
    group_samples: tuple[GroupSample, ...] = ()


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
