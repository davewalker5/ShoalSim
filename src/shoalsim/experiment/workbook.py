"""Read the group-weighted Population measurements and workbook provenance."""

from __future__ import annotations

from math import isclose, isfinite
from pathlib import Path
from typing import TYPE_CHECKING
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile

from shoalsim.analysis.analysis_tables import settings_rows
from shoalsim.analysis.run_analysis import AGGREGATE_METRICS
from shoalsim.experiment.models import SUMMARY_METRICS, Number, RunInput
from shoalsim.model.configuration import MODEL_VERSION
from shoalsim.persistence.analysis_preset import AnalysisPreset
from shoalsim.persistence.preset import Preset

if TYPE_CHECKING:
    from openpyxl.workbook import Workbook

TIME_COLUMN = "Simulation time (s)"
_GROUP_WEIGHTED_HEADINGS = {
    pair[0].field: pair[0].heading for pair in AGGREGATE_METRICS
}
POPULATION_COLUMNS = (
    TIME_COLUMN,
    *(_GROUP_WEIGHTED_HEADINGS[field] for field, _ in SUMMARY_METRICS),
)

# These export versions preserve the same Population measures and units.
SUPPORTED_EXPORT_SCHEMAS = frozenset(range(2, 9))


def _fields(workbook: Workbook, sheet: str) -> dict[str, object]:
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

        fields[label] = value

    return fields


def _metadata_number(
    metadata: dict[str, object], key: str, *, positive: bool = False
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
    workbook: Workbook,
    metadata: dict[str, object],
    simulation: Preset,
    analysis: AnalysisPreset,
) -> tuple[str, ...]:
    """Compare recorded settings and presets wherever the workbook records both.

    :param workbook: Open analysis workbook.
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
        actual = _metadata_number(metadata, key)
        if actual is not None and not isclose(
            actual, value, rel_tol=1e-11, abs_tol=1e-12
        ):
            warnings.append(f"Metadata {key}: workbook {actual:g}, preset {value:g}")

    settings = _fields(workbook, "Settings")
    for key, value in settings_rows(simulation.config):
        if key in settings and settings[key] != value:
            warnings.append(
                f"Settings {key}: workbook {settings[key]!r}, preset {value!r}"
            )

    return tuple(warnings)


def _population(
    workbook: Workbook, threshold: float, recorded_interval: float | None
) -> tuple[list[Number], tuple[tuple[Number, ...], ...]]:
    """Validate the recorded time axis and select eligible group measurements.

    :param workbook: Open analysis workbook.
    :param threshold: Exclusive end of the settling period in simulation seconds.
    :param recorded_interval: Sample spacing in seconds if specified by the export.
    :return: Simulation times and eligible observations per summary metric.
    :raises ValueError: The sheet or a required observation is invalid.
    """
    if "Population" not in workbook.sheetnames:
        raise ValueError("missing Population sheet")

    rows = workbook["Population"].values
    headers = next(rows, ())
    for column in POPULATION_COLUMNS:
        if headers.count(column) != 1:
            raise ValueError(f"Population requires exactly one column named {column!r}")

    time_column, *metric_columns = (headers.index(name) for name in POPULATION_COLUMNS)
    times = []
    observations = [[] for _ in metric_columns]
    for row_number, row in enumerate(rows, start=2):
        if all(value is None for value in row):
            continue

        time = row[time_column]
        if type(time) not in (int, float) or not isfinite(time) or time < 0:
            raise ValueError(f"invalid simulation time in Population row {row_number}")

        if times and (
            time <= times[-1]
            or (
                recorded_interval is not None
                and not isclose(
                    time - times[-1], recorded_interval, rel_tol=1e-8, abs_tol=1e-12
                )
            )
        ):
            raise ValueError(
                f"inconsistent sampling time in Population row {row_number}"
            )

        times.append(time)
        for column, samples in zip(metric_columns, observations, strict=True):
            value = row[column]

            # A missing group measurement contributes no observation. Genuine
            # zeros still count, for example when group headings cancel.
            if value is None:
                continue

            if type(value) not in (int, float) or not isfinite(value):
                raise ValueError(
                    f"invalid {headers[column]} in Population row {row_number}"
                )

            # The observation at the settling boundary belongs to the settling
            # period. The summary describes behaviour strictly after it.
            if time > threshold:
                samples.append(value)

    for column, samples in zip(metric_columns, observations, strict=True):
        if not samples:
            raise ValueError(f"no {headers[column]} samples after {threshold:g} s")

    return times, tuple(tuple(samples) for samples in observations)


def read_run(folder: Path, workbook_name: str, threshold: float) -> RunInput:
    """Load one run's presets and analysis workbook with source-specific errors.

    :param folder: Numbered experiment directory.
    :param workbook_name: Workbook filename common to all runs.
    :param threshold: Exclusive lower bound for eligible simulation times.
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
            return _read_workbook(workbook, path, simulation, analysis, threshold)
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
    threshold: float,
) -> RunInput:
    """Interpret a supported export and compare its settings with the presets.

    :param workbook: Open analysis workbook.
    :param path: Source workbook path.
    :param simulation: Validated simulation preset.
    :param analysis: Validated analysis preset.
    :param threshold: Exclusive lower bound for eligible simulation times.
    :return: Workbook measurements and recorded context.
    :raises ValueError: Required workbook data is invalid.
    """
    metadata = _fields(workbook, "Metadata")
    schema = _metadata_number(metadata, "Export schema version")
    if schema is None or schema not in SUPPORTED_EXPORT_SCHEMAS:
        raise ValueError(f"unsupported or missing Export schema version: {schema!r}")

    metrics_version = _metadata_number(metadata, "Metrics version", positive=True)
    if metrics_version is not None and not metrics_version.is_integer():
        raise ValueError("Metrics version must be an integer")

    for key in ("Population (fish)", "Sample interval (steps)"):
        count = _metadata_number(metadata, key, positive=True)
        if count is not None and not count.is_integer():
            raise ValueError(f"Metadata {key} must be an integer")

    recorded_interval = _metadata_number(metadata, "Sample interval (s)", positive=True)
    interval = recorded_interval
    times, observations = _population(workbook, threshold, interval)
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

    warnings = _preset_warnings(workbook, metadata, simulation, analysis)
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
        observations,
        warnings,
    )
