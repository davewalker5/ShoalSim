"""Export a reproducible experiment report as standalone HTML and structured JSON."""

from dataclasses import asdict
from html import escape
from importlib.resources import files
from json import JSONEncoder
from pathlib import Path

from shoalsim.experiment.comparison import (
    COMPARISON_VERSION,
    RUN_MEAN_RANGE_RULE,
    AnalysisWindow,
    ComparativeAnalysis,
    MetricComparison,
    WindowComparison,
)
from shoalsim.experiment.models import Number
from shoalsim.experiment.output_paths import output_path
from shoalsim.experiment.report_charts import render_overlay
from shoalsim.persistence.write_atomic import write_atomically
from shoalsim.version import application_version

REPORT_SCHEMA_VERSION = 1
STATISTIC_NAMES = ("Mean", "Minimum", "Maximum", "Population SD")


def _number(value: Number | None) -> str:
    """Format a descriptive result for the HTML without changing its precision.

    :param value: Computed value, or None if unavailable.
    :return: Compact numeric display or the unavailable symbol.
    """
    return "—" if value is None else f"{value:.5g}"


def _table(headings: tuple[str, ...], rows: list[tuple[str, ...]]) -> str:
    """Render an escaped table with an accessible header row.

    :param headings: Column labels in rendered order.
    :param rows: Plain-text data rows.
    :return: HTML table within a scrollable container.
    """
    header = "".join(f'<th scope="col">{escape(label)}</th>' for label in headings)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(value)}</td>" for value in row) + "</tr>"
        for row in rows
    )
    return (
        f'<div class="table"><table><thead><tr>{header}</tr></thead>'
        f"<tbody>{body}</tbody></table></div>"
    )


def _window_label(window: AnalysisWindow) -> str:
    """Express the requested bounds and boundary inclusion in simulation seconds.

    :param window: Applied window definition.
    :return: Human-readable description of its time bounds.
    """
    terms = []
    if window.start_s is not None:
        operator = "≥" if window.include_start else ">"
        terms.append(f"time {operator} {window.start_s:g} s")

    if window.end_s is not None:
        terms.append(f"time ≤ {window.end_s:g} s")

    return " and ".join(terms) or "All recorded samples"


def _metric_table(result: MetricComparison) -> str:
    """Show per-run statistics together with the sample coverage behind them.

    :param result: One measurement basis in one analysis window.
    :return: HTML containing the per-run table and cross-run mean range.
    """
    label = f"{result.measurement.basis} {result.measurement.label.lower()}"
    rows = []
    for run in result.runs:
        actual_interval = (
            f"{_number(run.first_sample_s)}–{_number(run.last_sample_s)}"
            if run.first_sample_s is not None
            else "—"
        )
        observations = (
            "Series not exported"
            if run.sample_count is None
            else f"{run.observation_count} / {run.sample_count}"
        )
        stats = run.statistics or (None,) * len(STATISTIC_NAMES)
        rows.append((run.run_id, actual_interval, observations, *map(_number, stats)))

    unit = result.measurement.unit
    text = f"<h4>{escape(label)} ({escape(unit)})</h4>"
    text += _table(
        ("Run", "Observed interval (s)", "Valid / selected", *STATISTIC_NAMES), rows
    )
    if result.finding is None:
        return text + "<p>Cross-run comparison requires two runs with observations.</p>"

    finding = result.finding
    minimum_runs = escape(", ".join(finding.minimum_runs))
    maximum_runs = escape(", ".join(finding.maximum_runs))
    if finding.spread == 0:
        comparison = f"All available run means equal {_number(finding.minimum)}."
    else:
        comparison = (
            f"Run means range from {_number(finding.minimum)} (run {minimum_runs}) "
            f"to {_number(finding.maximum)} (run {maximum_runs}). "
            f"The spread is {_number(finding.spread)} {escape(unit)}."
        )

    mean, _, _, sd = result.across_run_means
    return text + (
        f"<p>{comparison} Mean of run means {_number(mean)}. "
        f"Population SD of run means {_number(sd)}.</p>"
    )


def _window_section(result: WindowComparison) -> str:
    """Render all measurement comparisons in one selected time window.

    :param result: Window definition and descriptive results.
    :return: HTML comparison section with coverage and findings.
    """
    title = escape(result.window.name)
    selection = escape(_window_label(result.window))
    metrics = "".join(_metric_table(metric) for metric in result.metrics)
    return f"<section><h2>{title}</h2><p>{selection}.</p>{metrics}</section>"


def _provenance(analysis: ComparativeAnalysis) -> str:
    """Render sources, recorded coverage and validation findings.

    :param analysis: Comparative results and their validated input context.
    :return: HTML provenance section.
    """
    experiment = analysis.experiment
    runs = experiment.runs
    coverage = [
        (
            run.folder.name,
            str(run.metadata.get("Seed", "Unavailable")),
            f"{run.folder.name}/{run.workbook.name}",
            f"{run.first_time:g}–{run.last_time:g}",
            _number(run.sample_interval),
            str(run.schema_version),
            str(run.metrics_version)
            if run.metrics_version is not None
            else "Unavailable",
        )
        for run in runs
    ]
    differences = [
        (name, *(str(value) for value in values))
        for name, values in experiment.differing_settings.items()
    ]
    warnings = [
        f"<li>Run {escape(run.folder.name)}. {escape(warning)}</li>"
        for run in runs
        for warning in run.warnings
    ]
    content = _table(
        (
            "Run",
            "Recorded seed",
            "Workbook",
            "Coverage (s)",
            "Interval (s)",
            "Export schema",
            "Metrics version",
        ),
        coverage,
    )
    warnings_html = (
        "<ul>" + "".join(warnings) + "</ul>"
        if warnings
        else "<p>Workbook validation reported no warnings.</p>"
    )
    return (
        "<section><h2>Sources and validation</h2>"
        + content
        + warnings_html
        + "<h3>Settings and coverage differences</h3>"
        + (
            _table(("Field", *(run.folder.name for run in runs)), differences)
            if differences
            else "<p>No differences recorded across these inputs.</p>"
        )
        + "<details><summary>Common settings and coverage</summary>"
        + _table(
            ("Field", "Value"),
            [(name, str(value)) for name, value in experiment.common_settings.items()],
        )
        + "</details></section>"
    )


def _render_html(analysis: ComparativeAnalysis, name: str) -> str:
    """Create a standalone comparative report with embedded trajectory charts.

    :param analysis: Analysed experiment with full-precision source measurements.
    :param name: Experiment directory name for display.
    :return: Complete HTML document.
    """
    title = f"{escape(name)} · Experiment analysis"
    runs = analysis.experiment.runs
    series_by_metric = {}
    for run in runs:
        for series in run.series:
            series_by_metric.setdefault(series.measurement, []).append(
                (run.folder.name, series)
            )

    charts = []
    for metric, traces in series_by_metric.items():
        heading = escape(f"{metric.basis} {metric.label.lower()} ({metric.unit})")
        chart = render_overlay(tuple(traces), analysis.experiment.threshold)
        charts.append(f"<figure><h3>{heading}</h3>{chart}</figure>")

    windows = "".join(_window_section(window) for window in analysis.windows)
    # Embed the bundled stylesheet so the exported report can be moved on its own.
    stylesheet = files("shoalsim").joinpath("assets", "experiment-report.css")
    styles = stylesheet.read_text(encoding="utf-8")
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{title}</title><style>\n{styles}</style></head><body><main>"
        f"<h1>{title}</h1><p>{len(runs)} validated run(s). "
        '<a href="analysis-results.json">Structured results and source rows</a></p>'
        "<p>Each run contributes one mean to cross-run statistics. Each mean uses "
        "available observations within the selected window. These comparisons "
        "describe the recorded runs. Check coverage and settings before interpreting "
        "differences.</p>"
        + windows
        + "<section><h2>Recorded trajectories</h2>"
        + "<p>All saved times are shown. Gaps indicate unavailable measurements.</p>"
        + "".join(charts)
        + "</section>"
        + _provenance(analysis)
        + "</main></body></html>\n"
    )


def _json_payload(analysis: ComparativeAnalysis, root: Path) -> dict[str, object]:
    """Gather reproducible results, source coordinates and validation evidence.

    :param analysis: Analysed experiment with source measurements.
    :param root: Experiment root used to resolve relative source paths.
    :return: JSON-compatible payload with the report schema version.
    """
    experiment = analysis.experiment
    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "analyser_version": COMPARISON_VERSION,
        "shoalsim_version": application_version(),
        "experiment_root": str(root.absolute()),
        "time_unit": "s",
        "statistics_order": STATISTIC_NAMES,
        "rules": [RUN_MEAN_RANGE_RULE],
        "settling_threshold_s": experiment.threshold,
        "validation": {
            "common_settings": experiment.common_settings,
            "differing_settings": experiment.differing_settings,
            "run_order": [run.folder.name for run in experiment.runs],
            "excluded_runs": [],
        },
        "runs": [
            {
                "id": run.folder.name,
                "sources": {
                    "workbook": str(run.workbook.relative_to(root)),
                    "simulation_preset": str(
                        run.folder.relative_to(root) / "simulation.json"
                    ),
                    "analysis_preset": str(
                        run.folder.relative_to(root) / "analysis.json"
                    ),
                },
                "export_schema": run.schema_version,
                "metrics_version": run.metrics_version,
                "workbook_metadata": run.metadata,
                "workbook_settings": run.effective_settings,
                "warnings": run.warnings,
                "coverage_s": (run.first_time, run.last_time),
                "sample_interval_s": run.sample_interval,
                "series": [asdict(series) for series in run.series],
            }
            for run in experiment.runs
        ],
        "windows": [asdict(window) for window in analysis.windows],
    }


def export_report(
    analysis: ComparativeAnalysis, root: Path, destination: Path
) -> tuple[Path, Path]:
    """Publish HTML and JSON in a directory outside the numbered source runs.

    :param analysis: Completed comparative analysis.
    :param root: Experiment directory used to identify source workbooks.
    :param destination: Directory for report.html and analysis-results.json.
    :return: Paths to the written HTML and JSON files.
    :raises ValueError: A destination aliases another file or a run source.
    :raises OSError: The report files cannot be written.
    """
    runs = analysis.experiment.runs
    report = destination / "report.html"
    results = destination / "analysis-results.json"
    for path in (report, results):
        output_path(path, runs)
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise ValueError(f"report output must be a regular file: {path}")

    html = _render_html(analysis, root.resolve().name)
    payload = _json_payload(analysis, root)
    destination.mkdir(parents=True, exist_ok=True)

    # Publish exact source results first so a newly written HTML report can
    # immediately link to its backing evidence.
    encoder = JSONEncoder(ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    write_atomically(
        results, (chunk.encode("utf-8") for chunk in encoder.iterencode(payload))
    )
    write_atomically(report, (html.encode("utf-8"),))
    return report, results
