"""Export a reproducible experiment report as standalone HTML and structured JSON."""

from dataclasses import asdict
from html import escape
from importlib.resources import files
from json import JSONEncoder
from pathlib import Path
from textwrap import indent

from shoalsim.analysis.rotational_events import RotationalEventType
from shoalsim.experiment.comparison import (
    COMPARISON_VERSION,
    RUN_MEAN_RANGE_RULE,
    AnalysisWindow,
    ComparativeAnalysis,
    MetricComparison,
    WindowComparison,
)
from shoalsim.experiment.episodes import EPISODE_RULE, BehaviouralEpisode, RunEpisodes
from shoalsim.experiment.milestones import (
    MILESTONE_RULE,
    RunMilestones,
    TrajectoryMilestones,
    structure_series,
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
    header = "\n".join(f'<th scope="col">{escape(label)}</th>' for label in headings)
    body = "\n".join(
        "<tr>\n"
        + indent("\n".join(f"<td>{escape(value)}</td>" for value in row), "  ")
        + "\n</tr>"
        for row in rows
    )
    return (
        '<div class="table">\n  <table>\n    <thead>\n      <tr>\n'
        + indent(header, "        ")
        + "\n      </tr>\n    </thead>\n    <tbody>\n"
        + indent(body, "      ")
        + "\n    </tbody>\n  </table>\n</div>\n"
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
    text = f"<h4>{escape(label)} ({escape(unit)})</h4>\n"
    text += _table(
        ("Run", "Observed interval (s)", "Valid / selected", *STATISTIC_NAMES), rows
    )
    if result.finding is None:
        return (
            text + "<p>Cross-run comparison requires two runs with observations.</p>\n"
        )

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
        f"Population SD of run means {_number(sd)}.</p>\n"
    )


def _window_section(result: WindowComparison) -> str:
    """Render all measurement comparisons in one selected time window.

    :param result: Window definition and descriptive results.
    :return: HTML comparison section with coverage and findings.
    """
    title = escape(result.window.name)
    selection = escape(_window_label(result.window))
    metrics = "".join(_metric_table(metric) for metric in result.metrics)
    content = f"<h2>{title}</h2>\n<p>{selection}.</p>\n{metrics}"
    return f"<section>\n{indent(content, '  ')}</section>\n"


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
        "<ul>\n" + indent("\n".join(warnings), "  ") + "\n</ul>\n"
        if warnings
        else "<p>Workbook validation reported no warnings.</p>\n"
    )
    section = (
        "<h2>Sources and validation</h2>\n"
        + content
        + warnings_html
        + "<h3>Settings and coverage differences</h3>\n"
        + (
            _table(("Field", *(run.folder.name for run in runs)), differences)
            if differences
            else "<p>No differences recorded across these inputs.</p>\n"
        )
        + "<details>\n  <summary>Common settings and coverage</summary>\n"
        + indent(
            _table(
                ("Field", "Value"),
                [
                    (name, str(value))
                    for name, value in experiment.common_settings.items()
                ],
            ),
            "  ",
        )
        + "</details>\n"
    )
    return f"<section>\n{indent(section, '  ')}</section>\n"


def _milestone_cells(trajectory: TrajectoryMilestones) -> tuple[str, ...]:
    """Format observed crossings, sustained intervals and stability evidence.

    :param trajectory: Full-run results for one run and measurement.
    :return: Plain text for the crossing, confirmation, episodes and coverage cells.
    """
    if not trajectory.valid_samples:
        return ("Unavailable", "Unavailable", "—", str(trajectory.unavailable_samples))

    first = f"{trajectory.first.time_s:g} s" if trajectory.first else "Never attained"
    episodes = trajectory.episodes
    sustained = (
        f"{episodes[0].onset.time_s:g} s "
        f"(confirmed {episodes[0].confirmation.time_s:g} s)"
        if episodes
        else "Never confirmed"
    )
    details = "; ".join(
        f"{episode.onset.time_s:g}–{episode.end.time_s:g} s "
        f"({episode.duration_s:g} s, {episode.end_reason}"
        + (", recovery" if episode.recovery else "")
        + f", population SD {episode.population_sd:.4g})"
        for episode in episodes
    )
    return first, sustained, details or "—", str(trajectory.unavailable_samples)


def _group_order_cells(run: RunMilestones) -> tuple[str, ...]:
    """Summarise final spatial counts and exported group-level order evidence.

    :param run: Full-run assessment for one replicate.
    :return: Plain text for the replicate's spatial and group-event cells.
    """
    final = run.final_structure
    structure = (
        f"{final.groups} groups, {final.singletons} singletons, "
        f"largest {final.largest_group}/{final.population} fish at {final.time_s:g} s"
        if final
        else "Unavailable"
    )
    order = run.group_order
    if order is None:
        return run.run_id, structure, "Unavailable", "Unavailable"

    establishments = [
        event for event in order.events if event.kind == RotationalEventType.ESTABLISHED
    ]
    first = min(establishments, key=lambda event: event.onset_s, default=None)
    group = (
        f"{first.group} at {first.onset_s:g} s, confirmed {first.confirmation_s:g} s "
        f"(Event Timeline row {first.row})"
        if first
        else "Never confirmed"
    )
    group += (
        f". {len(establishments)} confirmed establishments, "
        f"{len(order.events) - len(establishments)} losses"
    )
    settings = order.settings
    criteria = (
        f"≥ {settings.establishment_threshold:g} for "
        f"{settings.establishment_persistence:g} s; loss below "
        f"{settings.loss_threshold:g} for {settings.loss_persistence:g} s"
        if settings
        else "Unavailable"
    )
    return run.run_id, structure, group, criteria


def _milestones_section(analysis: ComparativeAnalysis) -> str:
    """Compare when and for how long each replicate sustained behaviour.

    :param analysis: Experiment comparison with full-run milestone evidence.
    :return: HTML section with interpretation, thresholds and replicate comparisons.
    """
    settings = analysis.milestone_settings
    parts = [
        "<h2>Emergence, aggregation and stability</h2>",
        "<p>Milestones use all recorded samples. A first crossing can be temporary. "
        "A sustained span begins at the first qualifying sample once persistence "
        "is confirmed. Times at the start or end of the recording are coverage "
        "limits. Missing samples interrupt established spans.</p>",
        f"<p>Grouped fraction ≥ {settings.aggregation:g}; largest group fraction "
        f"≥ {settings.dominant_group:g}. Both divide by all fish, including "
        f"singletons. Group-weighted order and polarisation establish at "
        f"≥ {settings.establishment:g} and are lost below {settings.loss:g}. "
        f"Entry and exit require {settings.persistence_s:g} s of consecutive "
        "qualifying observations. Aggregation exits below its entry threshold.</p>",
    ]
    measurements = dict.fromkeys(
        item.measurement for run in analysis.milestones for item in run.trajectories
    )
    for measurement in measurements:
        rows = []
        onsets = []
        durations = []
        for run in analysis.milestones:
            result = next(
                (item for item in run.trajectories if item.measurement == measurement),
                None,
            )
            if result is None:
                rows.append((run.run_id, "Unavailable", "Unavailable", "—", "—"))
                continue

            rows.append((run.run_id, *_milestone_cells(result)))
            if result.episodes:
                onsets.append(result.episodes[0].onset.time_s)
                durations.append(sum(episode.duration_s for episode in result.episodes))

        heading = escape(f"{measurement.basis} · {measurement.label}")
        parts.append(f"<h3>{heading}</h3>")
        if len(onsets) >= 2:
            parts.append(
                f"<p>Established in {len(onsets)} of {len(rows)} runs. "
                f"First sustained onset ranges from {min(onsets):g} "
                f"to {max(onsets):g} s. "
                f"Total established time ranges from {min(durations):g} to "
                f"{max(durations):g} s among those runs.</p>"
            )

        parts.append(
            _table(
                (
                    "Run",
                    "First crossing",
                    "First sustained onset",
                    "Established spans",
                    "Unavailable samples",
                ),
                rows,
            )
        )

    parts.append("<h3>Final spatial structure and confirmed group rotation</h3>")
    parts.append("<p>Group events use the workbook's recorded detector settings.</p>")
    parts.append(
        _table(
            (
                "Run",
                "Final structure",
                "Recorded group rotation",
                "Group detector criteria",
            ),
            [_group_order_cells(run) for run in analysis.milestones],
        )
    )
    content = "\n".join(part.rstrip("\n") for part in parts)
    return f"<section>\n{indent(content, '  ')}\n</section>\n"


def _episode_cells(episode: BehaviouralEpisode) -> tuple[str, ...]:
    """Show a candidate with the interval and evidence needed to inspect it.

    :param episode: Analysed candidate within one recording.
    :return: Plain text for the evidence table.
    """
    boundaries = []
    if episode.starts_at_recording_boundary:
        boundaries.append("Replay starts at coverage limit")

    if episode.ends_at_recording_boundary:
        boundaries.append("Replay ends at coverage limit")

    if episode.reintegration_observed is False:
        boundaries.append("No linked reintegration observed")

    if episode.rotation_rows:
        boundaries.append("Associated rotation transition")

    readings = "; ".join(
        f"row {sample.row}: {sample.group} at {sample.time_s:g} s, {sample.fish} fish, "
        f"polarisation {_number(sample.polarisation)}, "
        f"rotation {_number(sample.rotation)}"
        for sample in episode.measurements
    )
    return (
        episode.kind,
        str(episode.status),
        ", ".join(episode.groups),
        f"{episode.onset_s:g}–{episode.last_evidence_s:g}",
        f"{episode.inspection_start_s:g}–{episode.inspection_end_s:g}",
        "; ".join(boundaries) or "—",
        ", ".join(map(str, sorted((*episode.structural_rows, *episode.rotation_rows)))),
        readings or "Unavailable",
    )


def _episode_details(run: RunEpisodes) -> str:
    """Present a run's raw event rates, candidates and recommended replay interval.

    :param run: Timeline results and grouped candidate episodes for one recording.
    :return: HTML containing run-specific evidence.
    """
    parts = [f"<h3>Run {escape(run.run_id)}</h3>"]
    if run.timeline is None:
        parts.append("<p>Typed structural timeline unavailable.</p>")

    if run.rotations is None:
        parts.append("<p>Confirmed group rotation evidence unavailable.</p>")

    if run.counts:
        counts = [
            (event.kind, str(event.status), str(event.count), _number(event.per_minute))
            for event in run.counts
        ]
        parts.extend(
            (
                "<details>\n  <summary>Raw event counts and rates</summary>",
                indent(
                    _table(("Event", "Status", "Rows", "Rows per min"), counts), "  "
                ),
                "</details>",
            )
        )

    if run.recording is None:
        parts.append("<p>Recording unavailable for visual verification.</p>")

    if not run.episodes:
        if run.timeline is not None or run.rotations is not None:
            parts.append("<p>No candidate episodes in the recorded coverage.</p>")

        return "\n".join(part.rstrip("\n") for part in parts)

    headings = (
        "Candidate",
        "Anchor status",
        "Group IDs",
        "Evidence span (s)",
        "Replay (s)",
        "Coverage and outcome",
        "Event Timeline rows",
        "Groups readings",
    )
    recommended = run.recommended
    if recommended is not None and run.recording is not None:
        parts.append(f"<p>Suggested visual check in {escape(run.recording)}.</p>")
        parts.append(_table(headings, [_episode_cells(recommended)]))

    parts.extend(
        (
            f"<details>\n  <summary>All {len(run.episodes)} candidates</summary>",
            indent(
                _table(headings, [_episode_cells(item) for item in run.episodes]), "  "
            ),
            "</details>",
        )
    )
    return "\n".join(part.rstrip("\n") for part in parts)


def _episodes_section(analysis: ComparativeAnalysis) -> str:
    """Compare candidate activity across runs and put it in sampling context.

    :param analysis: Experiment comparison with run-local episode findings.
    :return: HTML section with cross-run findings and drill-down evidence.
    """
    parts = [
        "<h2>Group dynamics and candidate episodes</h2>",
        "<p>Initial sightings are separate from subsequent events. Raw counts describe "
        "timeline rows. Candidate counts combine related lifecycle, membership and "
        "rotation rows. Reintegrations require a confirmed split and later confirmed "
        "merger with at least two surviving branch identities. A shared group links "
        "rotation to a lifecycle boundary within one recorded sample. The associations "
        "describe timing and shared group identities.</p>",
        "<p>Replay intervals include a neighbouring sample on each side where coverage "
        "allows. Group IDs apply within each run.</p>",
    ]
    activity = []
    rates = []
    for run in analysis.episodes:
        start, end = run.coverage_s
        activity.append(
            (
                run.run_id,
                f"{start:g}–{end:g}",
                _number(run.initial_observations),
                _number(run.confirmed_lifecycle_count),
                _number(run.confirmed_lifecycle_per_minute),
                _number(run.reintegration_count),
            )
        )
        if run.confirmed_lifecycle_per_minute is not None:
            rates.append((run.confirmed_lifecycle_per_minute, run.run_id))

    parts.append(
        _table(
            (
                "Run",
                "Coverage (s)",
                "Initial sightings",
                "Confirmed lifecycle candidates",
                "Confirmed per min",
                "Linked reintegrations",
            ),
            activity,
        )
    )
    if len(rates) > 1:
        low, high = min(rates)[0], max(rates)[0]
        if low < high:
            low_runs = ", ".join(run for rate, run in rates if rate == low)
            high_runs = ", ".join(run for rate, run in rates if rate == high)
            parts.append(
                f"<p>Confirmed lifecycle activity ranged from {low:.4g}/min "
                f"(run {escape(low_runs)}) to {high:.4g}/min "
                f"(run {escape(high_runs)}).</p>"
            )

    parts.extend(_episode_details(run) for run in analysis.episodes)
    content = "\n".join(part.rstrip("\n") for part in parts)
    return f"<section>\n{indent(content, '  ')}\n</section>\n"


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
        for series in (*run.series, *structure_series(run)):
            series_by_metric.setdefault(series.measurement, []).append(
                (run.folder.name, series)
            )

    assessments = {
        item.measurement: item
        for run in analysis.milestones
        for item in run.trajectories
    }
    charts = []
    for metric, traces in series_by_metric.items():
        heading = escape(f"{metric.basis} {metric.label.lower()} ({metric.unit})")
        assessed = assessments.get(metric)
        references = ()
        if assessed is not None:
            references = (("Entry", assessed.threshold),)
            if assessed.loss_threshold != assessed.threshold:
                references += (("Loss", assessed.loss_threshold),)

        chart = render_overlay(tuple(traces), analysis.experiment.threshold, references)
        content = indent(f"<h3>{heading}</h3>\n{chart}", "  ")
        charts.append(f"<figure>\n{content}\n</figure>")

    windows = "".join(_window_section(window) for window in analysis.windows)
    # Embed the bundled stylesheet so the exported report can be moved on its own.
    stylesheet = files("shoalsim").joinpath("assets", "experiment-report.css")
    styles = stylesheet.read_text(encoding="utf-8")
    # Indent blocks at their boundaries. Keep inline links with the surrounding
    # text so formatting cannot introduce spaces within sentences.
    body = (
        f"<h1>{title}</h1>\n<p>{len(runs)} validated run(s). "
        '<a href="analysis-results.json">Structured results and source rows</a></p>\n'
        "<p>Each run contributes one mean to cross-run statistics. Each mean uses "
        "available observations within the selected window. These comparisons "
        "describe the recorded runs. Check coverage and settings before interpreting "
        "differences.</p>\n"
        + _milestones_section(analysis)
        + _episodes_section(analysis)
        + windows
        + "<section>\n  <h2>Recorded trajectories</h2>\n"
        + "  <p>All saved times are shown. "
        "Gaps indicate unavailable measurements.</p>\n"
        + indent("\n".join(charts) + "\n", "  ")
        + "</section>\n"
        + _provenance(analysis)
    )
    return (
        '<!doctype html>\n<html lang="en">\n  <head>\n'
        '    <meta charset="utf-8">\n'
        '    <meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"    <title>{title}</title>\n"
        f"    <style>\n{indent(styles, '      ')}    </style>\n"
        "  </head>\n  <body>\n    <main>\n"
        f"{indent(body, '      ')}"
        "    </main>\n  </body>\n</html>\n"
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
        "rules": [RUN_MEAN_RANGE_RULE, MILESTONE_RULE, EPISODE_RULE],
        "group_dynamics": [asdict(run) for run in analysis.episodes],
        "milestone_settings": asdict(analysis.milestone_settings),
        "milestones": [asdict(run) for run in analysis.milestones],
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
                "series": [
                    asdict(series) for series in (*run.series, *structure_series(run))
                ],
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
