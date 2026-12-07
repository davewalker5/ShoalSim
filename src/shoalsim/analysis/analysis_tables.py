"""Share the analysis table layouts between the window and workbook."""

from collections.abc import Iterator

from shoalsim.analysis.run_analysis import METRICS, RunAnalysis, format_value
from shoalsim.model.configuration import MODEL_VERSION, NUMERIC_CONTROLS, Configuration
from shoalsim.model.settings_metadata import CHOICES, GROUPS, PREDATOR_ENABLED_LABEL

SUMMARY_HEADERS = (
    "Metric",
    "Valid",
    "Unavailable",
    "Minimum",
    "Maximum",
    "Mean",
    "Median",
    "SD",
)


def summary_rows(
    analysis: RunAnalysis,
) -> Iterator[tuple[str | int | float | None, ...]]:
    """
    List statistics in metric order, with gaps for undefined statistics.

    :param analysis: Completed recording analysis.
    :return: Rows in the order of the summary table headings.
    """
    for metric, summary in zip(METRICS, analysis.summaries, strict=True):
        yield (
            metric.heading,
            summary.valid,
            summary.unavailable,
            summary.minimum,
            summary.maximum,
            summary.mean,
            summary.median,
            summary.standard_deviation,
        )


def settings_rows(config: Configuration) -> list[tuple[str, str | int | float]]:
    """
    List the applied settings using the simulation editor's names and order.

    :param config: Configuration saved with the recording.
    :return: Display names and applied setting values.
    """
    rows = []
    for _, names in GROUPS:
        for name in names:
            value = getattr(config, name)
            if name == "predator_enabled":
                rows.append((PREDATOR_ENABLED_LABEL, "On" if value else "Off"))
            elif name in CHOICES:
                rows.append((CHOICES[name][0], value.value))
            else:
                rows.append((NUMERIC_CONTROLS[name].label, value))

    return rows


def metadata_rows(analysis: RunAnalysis) -> tuple[tuple[str, str], ...]:
    """
    Describe the source recording, retained samples and metric settings.

    :param analysis: Completed recording analysis.
    :return: Labelled metadata in display order.
    """
    recording = analysis.recording
    config = recording.config
    coverage = (
        "Recording interrupted. Results cover the retained samples."
        if recording.interrupted
        else "Coverage ends at the last saved sample."
    )
    return (
        ("Filename", analysis.source.name),
        ("Checksum (SHA-256)", recording.source_checksum or "Unavailable"),
        ("Population (fish)", str(config.population)),
        ("Seed", str(config.seed)),
        ("Timestep (s)", format_value(config.time_step)),
        ("Sample interval (steps)", str(recording.interval)),
        (
            "Sample interval (s)",
            format_value(recording.interval * config.time_step),
        ),
        (
            "Recorded steps",
            f"{recording.samples[0].step}–{recording.samples[-1].step}",
        ),
        (
            "Recorded time (s)",
            f"{format_value(analysis.times[0])}–{format_value(analysis.times[-1])}",
        ),
        ("Samples", f"{len(recording.samples):,}"),
        ("Model version", str(MODEL_VERSION)),
        ("Recording schema version", str(analysis.recording.schema_version)),
        ("Metrics version", str(analysis.metric_version)),
        ("Encounter threshold (BL)", format_value(analysis.encounter_distance)),
        ("Coverage", coverage),
    )
