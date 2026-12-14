"""Render selected experiment interpretations as standalone HTML."""

from html import escape
from importlib.resources import files
from pathlib import Path

from shoalsim.interpretation.evidence import Evidence
from shoalsim.interpretation.findings import (
    AGGREGATION,
    CHARACTERISTICS,
    DYNAMICS,
    EMERGENCE,
    ENGINE_VERSION,
    MATERIAL_ORDER_DIFFERENCE,
    SIMILAR_RUN_MEANS,
    TRAJECTORIES,
    VALIDITY,
    number,
)
from shoalsim.interpretation.synthesis import Synthesis

REPORT_SECTIONS = (
    (VALIDITY, "Experiment Overview and Validity"),
    (AGGREGATION, "Spatial Aggregation"),
    (EMERGENCE, "Emergence, Establishment and Stability"),
    (CHARACTERISTICS, "Behavioural Characteristics and Measurement Bases"),
    (DYNAMICS, "Group Dynamics"),
    (TRAJECTORIES, "Noteworthy Developmental Trajectories"),
)


def _section(report: Synthesis, category: str, title: str, index: int) -> str:
    """Render selected findings and their compact verification references.

    :param report: Synthesised interpretation.
    :param category: Finding category.
    :param title: Section title.
    :param index: Stable navigation anchor.
    :return: Section HTML, or an empty string for an inapplicable section.
    """
    findings = [finding for finding in report.findings if finding.category == category]
    if not findings:
        return ""

    observations = []
    for finding in findings:
        interpretation = (
            f" <span>{escape(finding.interpretation)}</span>"
            if finding.interpretation
            else ""
        )
        observations.append(
            f'<li data-rule="{escape(finding.rule)}">'
            f"<strong>{escape(finding.scope)}.</strong> "
            f"{escape(finding.observation)}{interpretation}</li>"
        )

    references = "".join(
        f"<li>{escape(scope)} · <code>{escape(rule)}</code> · {escape(source)}</li>"
        for scope, rule, source in dict.fromkeys(
            (item.scope, item.rule, item.source) for item in findings
        )
    )
    return (
        f'<section id="section-{index}"><h2>{escape(title)}</h2>'
        f'<ul class="findings">{"".join(observations)}</ul>'
        '<details class="references"><summary>Evidence references</summary>'
        f"<ul>{references}</ul></details></section>"
    )


def _recommendations(report: Synthesis) -> str:
    """Render replay intervals and explain why each question was selected.

    :param report: Synthesised interpretation.
    :return: Escaped HTML with directed follow-up questions.
    """
    items = []
    for investigation, reason in report.investigations:
        times = ", ".join(
            f"Run {run} {number(start)}–{number(end)} s"
            for run, start, end in investigation.intervals
        )
        items.append(
            f"<li><strong>{escape(times)}.</strong> "
            f"{escape(investigation.question)} {escape(reason)}</li>"
        )

    return (
        f'<ol class="findings">{"".join(items)}</ol>'
        if items
        else "<p>No specific replay interval was selected from the evidence.</p>"
    )


def render_report(evidence: Evidence, report: Synthesis, has_analysis: bool) -> str:
    """Render the report with relative source links and reproducible provenance.

    :param evidence: Validated input and source hash.
    :param report: Findings and investigations selected for presentation.
    :param has_analysis: Whether the quantitative HTML report exists nearby.
    :return: Complete HTML document.
    """
    source = evidence.source
    name = escape(Path(source["experiment_root"]).name or source["experiment_root"])
    css = files("shoalsim.assets").joinpath("experiment-report.css").read_text("utf-8")
    analysis = (
        ' · <a href="report.html">Quantitative analysis</a>' if has_analysis else ""
    )
    sections = []
    links = []
    for index, (category, title) in enumerate(REPORT_SECTIONS):
        section = _section(report, category, title, index)
        if section:
            sections.append(section)
            links.append(f'<li><a href="#section-{index}">{escape(title)}</a></li>')

    headlines = "".join(f"<li>{escape(item)}</li>" for item in report.headlines)
    settings = source["milestone_settings"]
    rules = escape(", ".join(report.evaluated_rules))
    return f"""<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Experiment Interpretation · {name}</title>
<style>{css}
.findings li {{margin-block: .45rem}}
.references {{overflow-wrap: anywhere}}
.provenance {{overflow-wrap: anywhere}}
@media print {{
    nav, .references {{display: none}}
    h2 {{break-after: avoid}}
    .findings li {{break-inside: avoid}}
}}
</style></head>
<body><main>
<h1>Experiment Interpretation · {name}</h1>
<p><a href="analysis-results.json">Structured analysis evidence</a>{analysis}</p>
<nav aria-label="Report sections"><ul>
{links[0]}<li><a href="#headlines">Headline Findings</a></li>
{"".join(links[1:])}
<li><a href="#investigations">Recommended investigations</a></li>
<li><a href="#criteria">Definitions, limitations and provenance</a></li>
</ul></nav>
{sections[0]}
<section id="headlines"><h2>Headline Findings</h2>
<ul class="findings">{headlines}</ul></section>
{"".join(sections[1:])}
<section id="investigations"><h2>Recommended investigations</h2>
{_recommendations(report)}</section>
<section id="criteria"><h2>Definitions, limitations and provenance</h2>
<p>Entry criteria: grouped fraction ≥ {number(settings["aggregation"])},
largest-group fraction ≥ {number(settings["dominant_group"])}, order ≥
{number(settings["establishment"])}. Order loss &lt; {number(settings["loss"])}.
Spatial loss uses the corresponding entry threshold. Persistence
{number(settings["persistence_s"])} s separates a crossing from confirmation.
Delayed dominance is highlighted when its lag exceeds the median paired lag
by more than the persistence duration. Reversed order is also shown.</p>
<p>The Full Run and Post-Settling windows overlap. Post-Settling starts strictly
after {number(source["settling_threshold_s"])} s, an analytical convention.
Group-weighted order gives groups equal weight, individual-weighted order weights
by group size, and whole-population order measures all fish together.
Material basis differences are ≥ {number(MATERIAL_ORDER_DIFFERENCE)} on
matched observations. Similar trajectory means differ by at most
{number(SIMILAR_RUN_MEANS)} and require complete full-run observations.</p>
<p>Runs are the independent experimental units. Differences are descriptive.
Failure to establish describes the sustained criterion. Brief or local behaviour
may still occur. Replay can investigate group identity, membership and physical
circumstances. Temporal proximity and aggregate measures alone leave causation
unresolved.</p>
<p class="provenance">ShoalSim {escape(source["shoalsim_version"])}, schema
{source["schema_version"]}, analyser {source["analyser_version"]}, interpretation
engine {ENGINE_VERSION}. Source SHA-256 <code>{evidence.digest}</code>.</p>
<details class="references"><summary>Rule provenance</summary>
<p>Source experiment {name}.</p>
<p>Source rules {escape(", ".join(source["rules"]))}.</p>
<p>Evaluated interpretation rules {rules}.</p></details></section>
</main></body></html>
"""
