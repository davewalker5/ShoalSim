"""Adapt ShoalSim workbook measurements and provenance to experiment inputs."""

from __future__ import annotations

from math import isclose, isfinite
from pathlib import Path
from re import fullmatch
from typing import TYPE_CHECKING
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile

from shoalsim.analysis.analysis_tables import settings_rows
from shoalsim.analysis.rotational_events import RotationalEventType, RotationalSettings
from shoalsim.analysis.run_analysis import AGGREGATE_METRICS, METRICS, Metric
from shoalsim.analysis.structural_events import StructuralEventType
from shoalsim.experiment.group_workbook import (
    read_group_samples,
    structural_observation,
)
from shoalsim.experiment.models import (
    GroupOrderEvent,
    GroupOrderEvidence,
    Measurement,
    MeasurementSeries,
    Number,
    RunInput,
    Setting,
    StructuralObservation,
    StructureSample,
)
from shoalsim.model.configuration import MODEL_VERSION
from shoalsim.persistence.analysis_preset import AnalysisPreset
from shoalsim.persistence.preset import Preset

if TYPE_CHECKING:
    from openpyxl.workbook import Workbook

TIME_COLUMN = "Simulation time (s)"
_CORE_FIELDS = {"polarisation", "rotational_order", "mean_nearest_neighbour_distance"}
_CORE_METRICS = tuple(metric for metric in METRICS if metric.field in _CORE_FIELDS)
_WEIGHTED_METRICS = tuple(
    pair for pair in AGGREGATE_METRICS if pair[0].field in _CORE_FIELDS
)
_GROUP_COLUMNS = tuple(
    (original, pair[0], "Group-weighted")
    for original, pair in zip(_CORE_METRICS, _WEIGHTED_METRICS, strict=True)
)
_INDIVIDUAL_COLUMNS = tuple(
    (original, pair[1], "Individual-weighted")
    for original, pair in zip(_CORE_METRICS, _WEIGHTED_METRICS, strict=True)
)
_WHOLE_COLUMNS = tuple((metric, metric, "Whole population") for metric in _CORE_METRICS)
POPULATION_COLUMNS = (TIME_COLUMN, *(column.heading for _, column, _ in _GROUP_COLUMNS))

# These export versions preserve the same Population measures and units.
SUPPORTED_EXPORT_SCHEMAS = frozenset(range(2, 9))


def workbook_fields(workbook: Workbook, sheet: str) -> dict[str, Setting]:
    """Read labelled provenance fields from an export worksheet.

    :param workbook: Open analysis workbook.
    :param sheet: Export provenance worksheet name.
    :return: Recorded fields by heading, or an empty mapping if absent.
    :raises ValueError: A field has ambiguous values.
    """
    if sheet not in workbook.sheetnames:
        return {}

    rows = workbook[sheet].values
    next(rows, None)
    fields = {}
    for label, value in rows:
        if label is None and value is None:
            continue

        if not isinstance(label, str) or label in fields:
            raise ValueError(f"invalid or duplicate {sheet} field {label!r}")

        if value is not None and (
            type(value) not in (int, float, str, bool)
            or (isinstance(value, float) and not isfinite(value))
        ):
            raise ValueError(f"invalid {sheet} value for {label!r}: {value!r}")

        fields[label] = value

    return fields


def metadata_number(
    metadata: dict[str, Setting], key: str, *, positive: bool = False
) -> float | None:
    """Read a numeric metadata field, including values stored as display text.

    :param metadata: Recorded workbook provenance fields.
    :param key: Metadata field label.
    :param positive: Whether the field must be strictly positive.
    :return: The recorded value, or None if the field is absent.
    :raises ValueError: The recorded value is invalid.
    """
    if key not in metadata:
        return None

    value = metadata[key]
    try:
        if type(value) not in (int, float, str):
            raise ValueError

        number = float(value)
    except (ValueError, OverflowError) as error:
        raise ValueError(f"invalid Metadata value for {key}: {value!r}") from error

    if not isfinite(number) or (positive and number <= 0):
        raise ValueError(f"invalid Metadata value for {key}: {value!r}")

    return number


def _preset_warnings(
    settings: dict[str, Setting],
    metadata: dict[str, Setting],
    simulation: Preset,
    analysis: AnalysisPreset,
) -> tuple[str, ...]:
    """Compare recorded settings and presets wherever the workbook records both.

    :param settings: Recorded simulation settings.
    :param metadata: Workbook provenance fields.
    :param simulation: Validated simulation preset.
    :param analysis: Validated analysis preset.
    :return: Diagnostics identifying effective values that differ from presets.
    :raises ValueError: Numeric metadata is malformed.
    """
    expected = {
        "Model version": MODEL_VERSION,
        "Population (fish)": simulation.config.population,
        "Seed": simulation.config.seed,
        "Timestep (s)": simulation.config.time_step,
        "Sample interval (steps)": simulation.recording.interval,
        "Sample interval (s)": simulation.config.time_step
        * simulation.recording.interval,
        "Encounter threshold (BL)": analysis.encounter_distance,
        "Group distance (BL)": analysis.group_distance,
        "Rotational order establishment threshold": (
            analysis.rotational_order.establishment_threshold
        ),
        "Rotational order loss threshold": analysis.rotational_order.loss_threshold,
        "Rotational order establishment persistence (s)": (
            analysis.rotational_order.establishment_persistence
        ),
        "Rotational order loss persistence (s)": (
            analysis.rotational_order.loss_persistence
        ),
    }
    warnings = []

    # Some metadata values are exported as text rounded to 12 significant digits.
    for key, value in expected.items():
        actual = metadata_number(metadata, key)
        if actual is not None and not isclose(
            actual, value, rel_tol=1e-11, abs_tol=1e-12
        ):
            warnings.append(f"Metadata {key}: workbook {actual:g}, preset {value:g}")

    for key, value in settings_rows(simulation.config):
        if key in settings and settings[key] != value:
            warnings.append(
                f"Settings {key}: workbook {settings[key]!r}, preset {value!r}"
            )

    return tuple(warnings)


def _series(
    workbook: Workbook,
    sheet: str,
    required: tuple[tuple[Metric, Metric, str], ...],
    optional: tuple[tuple[Metric, Metric, str], ...],
    recorded_interval: float | None,
) -> tuple[MeasurementSeries, ...]:
    """Read aligned samples while retaining their weighting and workbook location.

    :param workbook: Open analysis workbook.
    :param sheet: Worksheet containing time-series measurements.
    :param required: Required metric definitions, workbook columns and bases.
    :param optional: Additional metric definitions, columns and bases to read.
    :param recorded_interval: Declared sample spacing in simulation seconds.
    :return: Time series in measurement order.
    :raises ValueError: Layout, sample time or numeric data is invalid.
    """
    if sheet not in workbook.sheetnames:
        if required:
            raise ValueError(f"missing {sheet} sheet")

        return ()

    source = workbook[sheet].values
    headers = next(source, ())
    required_headers = (TIME_COLUMN, *(metric.heading for _, metric, _ in required))
    for heading in required_headers:
        if headers.count(heading) != 1:
            raise ValueError(f"{sheet} requires exactly one column named {heading!r}")

    columns = (*required, *(entry for entry in optional if entry[1].heading in headers))
    for _, column, _ in columns:
        if headers.count(column.heading) > 1:
            raise ValueError(f"{sheet} has duplicate column {column.heading!r}")

    if not columns:
        return ()

    time_column = headers.index(TIME_COLUMN)
    indices = tuple(headers.index(column.heading) for _, column, _ in columns)
    times = []
    rows = []
    observations = [[] for _ in columns]
    for row_number, row in enumerate(source, start=2):
        if all(value is None for value in row):
            continue

        time = row[time_column]
        if type(time) not in (int, float) or not isfinite(time) or time < 0:
            raise ValueError(f"invalid simulation time in {sheet} row {row_number}")

        if times and (
            time <= times[-1]
            or (
                recorded_interval is not None
                and not isclose(
                    time - times[-1], recorded_interval, rel_tol=1e-8, abs_tol=1e-12
                )
            )
        ):
            raise ValueError(f"inconsistent sampling time in {sheet} row {row_number}")

        times.append(time)
        rows.append(row_number)
        for index, samples in zip(indices, observations, strict=True):
            value = row[index]

            # A blank cell preserves a gap in the sampled trajectory. Zero is
            # a valid measurement, for example when group headings cancel.
            if value is not None and (
                type(value) not in (int, float) or not isfinite(value)
            ):
                raise ValueError(
                    f"invalid {headers[index]} in {sheet} row {row_number}"
                )

            samples.append(value)

    if not times:
        raise ValueError(f"{sheet} has no time samples")

    sample_times = tuple(times)
    source_rows = tuple(rows)
    return tuple(
        MeasurementSeries(
            Measurement(metric.field, metric.label, metric.unit, basis),
            sheet,
            column.heading,
            sample_times,
            source_rows,
            tuple(samples),
        )
        for (metric, column, basis), samples in zip(columns, observations, strict=True)
    )


def read_structure_samples(
    workbook: Workbook, times: tuple[Number, ...], *, time_tolerance: float = 0.0
) -> tuple[StructureSample, ...]:
    """Read spatial population counts recorded at the same times as the metrics.

    :param workbook: Source workbook.
    :param times: Validated Population times in seconds.
    :param time_tolerance: Absolute tolerance in seconds for the sample axis.
    :return: Population structure evidence, if exported.
    :raises ValueError: The worksheet has inconsistent coverage or counts.
    """
    if "Spatial Structure" not in workbook.sheetnames:
        return ()

    rows = workbook["Spatial Structure"].values
    headings = next(rows, ())
    required = (
        TIME_COLUMN,
        "Population size",
        "Group count",
        "Singleton count",
        "Grouped individuals",
        "Largest group size",
    )
    if any(headings.count(label) != 1 for label in required):
        raise ValueError(
            "Spatial Structure is missing unique time or population columns"
        )

    indices = tuple(headings.index(label) for label in required)
    samples = []
    for row_number, row in enumerate(rows, start=2):
        if all(value is None for value in row):
            continue

        time, population, groups, singletons, grouped, largest = (
            row[index] for index in indices
        )
        if not all(
            type(value) is int and value >= 0
            for value in (population, groups, singletons, grouped, largest)
        ) or (
            not population
            or singletons + grouped != population
            or grouped < 2 * groups
            or (groups == 0) != (grouped == 0)
            or largest > grouped
            or (groups > 0 and largest < 2)
            or (groups == 0 and largest != 0)
        ):
            raise ValueError(
                f"invalid population counts in Spatial Structure row {row_number}"
            )

        if type(time) not in (int, float) or not isfinite(time):
            raise ValueError(f"invalid time in Spatial Structure row {row_number}")

        samples.append(
            StructureSample(time, row_number, population, groups, singletons, largest)
        )

    if len(samples) != len(times) or any(
        not isclose(sample.time_s, time, rel_tol=0, abs_tol=time_tolerance)
        for sample, time in zip(samples, times, strict=True)
    ):
        raise ValueError(
            "Spatial Structure and Population have different simulation times"
        )

    return tuple(samples)


def _timeline(
    workbook: Workbook,
    schema: float,
    metadata: dict[str, Setting],
    times: tuple[Number, ...],
) -> tuple[GroupOrderEvidence | None, tuple[StructuralObservation, ...] | None]:
    """Read structural and confirmed rotation transitions from the typed timeline.

    :param workbook: Source workbook.
    :param schema: Workbook export schema version.
    :param metadata: Effective analysis parameters recorded by the exporter.
    :param times: Recorded Population times in seconds.
    :return: Rotation and structural evidence, if exported.
    :raises ValueError: A recorded rotation event is malformed.
    """
    if schema < 8 or "Event Timeline" not in workbook.sheetnames:
        return None, None

    rows = workbook["Event Timeline"].values
    headings = next(rows, ())
    required = ("Time (s)", "Event Type", "Event description")
    if any(headings.count(label) != 1 for label in required):
        raise ValueError("Event Timeline is missing unique event columns")

    time_column, kind_column, description_column = (
        headings.index(label) for label in required
    )
    keys = (
        "Rotational order establishment threshold",
        "Rotational order loss threshold",
        "Rotational order establishment persistence (s)",
        "Rotational order loss persistence (s)",
    )
    values = tuple(metadata_number(metadata, key) for key in keys)
    settings = (
        RotationalSettings(*values)
        if all(value is not None for value in values)
        else None
    )
    following = dict(zip(times, (*times[1:], None), strict=True))
    events = []
    structural = []
    for row_number, row in enumerate(rows, start=2):
        kind = row[kind_column]
        if kind not in RotationalEventType and kind not in StructuralEventType:
            continue

        onset = row[time_column]
        description = row[description_column]
        if type(onset) not in (int, float) or onset not in following:
            raise ValueError(f"invalid onset in Event Timeline row {row_number}")

        if not isinstance(description, str):
            raise ValueError(f"missing description in Event Timeline row {row_number}")

        if kind in StructuralEventType:
            structural.append(
                structural_observation(
                    StructuralEventType(kind),
                    description,
                    onset,
                    following[onset],
                    row_number,
                )
            )
            continue

        match = fullmatch(
            r"(G[1-9][0-9]*) · Confirmed at (\S+) s \(step [0-9,]+\)",
            description,
        )
        if match is None:
            raise ValueError(
                f"invalid rotation transition in Event Timeline row {row_number}"
            )

        # Confirmation is rendered to 12 significant digits in the workbook.
        confirmation = float(match[2])
        if not isfinite(confirmation) or (
            (confirmation < onset and not isclose(confirmation, onset, rel_tol=1e-11))
            or (
                confirmation > times[-1]
                and not isclose(confirmation, times[-1], rel_tol=1e-11)
            )
        ):
            raise ValueError(
                f"invalid confirmation time in Event Timeline row {row_number}"
            )

        events.append(
            GroupOrderEvent(
                RotationalEventType(kind), match[1], onset, confirmation, row_number
            )
        )

    # Earlier or selective exports may carry a timeline without rotation analysis.
    if settings is None and not events:
        return None, tuple(structural)

    return GroupOrderEvidence(settings, tuple(events)), tuple(structural)


def read_run(folder: Path, workbook_name: str, *, comparative: bool) -> RunInput:
    """Load one run's presets and analysis workbook with source-specific errors.

    :param folder: Numbered experiment directory.
    :param workbook_name: Workbook filename common to all runs.
    :param comparative: Whether to load additional measurement bases.
    :return: Validated run input.
    :raises ValueError: A source is missing, invalid or unsupported.
    """
    simulation_path = folder / "simulation.json"
    analysis_path = folder / "analysis.json"
    path = folder / workbook_name
    try:
        simulation = Preset.load(simulation_path)
    except (OSError, ValueError) as error:
        raise ValueError(f"{simulation_path}: {error}") from error

    try:
        analysis = AnalysisPreset.load(analysis_path)
    except (OSError, ValueError) as error:
        raise ValueError(f"{analysis_path}: {error}") from error

    try:
        from openpyxl import load_workbook
        from openpyxl.utils.exceptions import InvalidFileException
    except ImportError as error:
        raise ValueError("Experiment analysis requires shoal-sim[analysis].") from error

    try:
        workbook = load_workbook(path, read_only=True, data_only=True)
        try:
            return _read_workbook(workbook, path, simulation, analysis, comparative)
        finally:
            workbook.close()

    except (
        OSError,
        ValueError,
        BadZipFile,
        InvalidFileException,
        ParseError,
        KeyError,
        TypeError,
        IndexError,
        OverflowError,
    ) as error:
        raise ValueError(f"{path}: {error}") from error


def _read_workbook(
    workbook: Workbook,
    path: Path,
    simulation: Preset,
    analysis: AnalysisPreset,
    comparative: bool,
) -> RunInput:
    """Interpret a supported export and compare its settings with the presets.

    :param workbook: Open analysis workbook.
    :param path: Source workbook path.
    :param simulation: Validated simulation preset.
    :param analysis: Validated analysis preset.
    :param comparative: Whether to load additional measurement bases.
    :return: Workbook measurements and recorded context.
    :raises ValueError: Required workbook data is invalid.
    """
    metadata = workbook_fields(workbook, "Metadata")
    schema = metadata_number(metadata, "Export schema version")
    if schema is None or schema not in SUPPORTED_EXPORT_SCHEMAS:
        raise ValueError(f"unsupported or missing Export schema version: {schema!r}")

    metrics_version = metadata_number(metadata, "Metrics version", positive=True)
    if metrics_version is not None and not metrics_version.is_integer():
        raise ValueError("Metrics version must be an integer")

    for key in ("Population (fish)", "Sample interval (steps)"):
        count = metadata_number(metadata, key, positive=True)
        if count is not None and not count.is_integer():
            raise ValueError(f"Metadata {key} must be an integer")

    recorded_interval = metadata_number(metadata, "Sample interval (s)", positive=True)
    interval = recorded_interval
    population = _series(
        workbook,
        "Population",
        _GROUP_COLUMNS,
        _INDIVIDUAL_COLUMNS if comparative else (),
        interval,
    )
    times = population[0].times
    if interval is None and len(times) > 1:
        interval = (times[-1] - times[0]) / (len(times) - 1)
        if any(
            not isclose(later - earlier, interval, rel_tol=1e-8, abs_tol=1e-12)
            for earlier, later in zip(times, times[1:])
        ):
            raise ValueError("Population timestamps do not have a consistent interval")

    sample_count = metadata.get("Samples")
    if sample_count is not None:
        count = str(sample_count).replace(",", "")
        if not count.isascii() or not count.isdecimal() or int(count) != len(times):
            raise ValueError("Metadata Samples does not match the Population row count")

    # Workbook coverage measures the saved observations, which may end before
    # the requested simulation duration if a run was interrupted.
    coverage = metadata.get("Recorded time (s)")
    if coverage is not None:
        expected = f"{times[0]:.12g}–{times[-1]:.12g}"
        if coverage != expected:
            raise ValueError(
                f"Metadata Recorded time (s) {coverage!r} differs from {expected!r}"
            )

    series = population
    if comparative and "Samples" in workbook.sheetnames:
        whole = _series(workbook, "Samples", (), _WHOLE_COLUMNS, interval)

        # ShoalSim exports both bases from the same recording. A mismatched
        # time axis would make a chart or window comparison misleading.
        if whole and whole[0].times != times:
            raise ValueError("Samples and Population have different simulation times")

        series += whole

    settings = workbook_fields(workbook, "Settings")
    warnings = _preset_warnings(settings, metadata, simulation, analysis)
    expected_interval = simulation.config.time_step * simulation.recording.interval
    if (
        recorded_interval is None
        and interval is not None
        and not isclose(interval, expected_interval, rel_tol=1e-8, abs_tol=1e-12)
    ):
        warnings += (
            f"Population sample interval: workbook {interval:g} s, "
            f"preset {expected_interval:g} s",
        )

    if str(metadata.get("Coverage", "")).startswith("Recording interrupted"):
        warnings += ("recording interrupted; coverage ends at the last saved sample",)

    rotation, structural = (
        _timeline(workbook, schema, metadata, times) if comparative else (None, None)
    )
    return RunInput(
        path.parent,
        path,
        simulation,
        analysis,
        int(schema),
        int(metrics_version) if metrics_version is not None else None,
        times[0],
        times[-1],
        interval,
        series,
        metadata,
        settings,
        warnings,
        read_structure_samples(workbook, times) if comparative else (),
        rotation,
        structural,
        read_group_samples(workbook, times) if comparative else (),
    )
