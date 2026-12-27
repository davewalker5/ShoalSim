"""Select experiment-level evidence and exceptions for the interpretation report."""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from statistics import median

from shoalsim.interpretation.evidence import Evidence, Record, metric_key
from shoalsim.interpretation.findings import (
    AGGREGATION,
    CHARACTERISTICS,
    DYNAMICS,
    EMERGENCE,
    MATERIAL_ORDER_DIFFERENCE,
    VALIDITY,
    Finding,
    Investigation,
    number,
)
from shoalsim.interpretation.rules import representative_episode


@dataclass(frozen=True)
class Synthesis:
    """Report selections and their underlying rule provenance."""

    headlines: tuple[str, ...]
    findings: tuple[Finding, ...]
    investigations: tuple[tuple[Investigation, str], ...]
    evaluated_rules: tuple[str, ...]


def _range(values: list[float]) -> str:
    """Format a range without repeating identical bounds.

    :param values: Available observations.
    :return: Single value, range or availability statement.
    """
    if not values:
        return "unavailable"

    low, high = min(values), max(values)
    return number(low) if low == high else f"{number(low)}–{number(high)}"


def _coverage(evidence: Evidence) -> list[Finding]:
    """Consolidate run metadata while retaining every recorded warning.

    :param evidence: Validated run inventory.
    :return: Shared coverage findings and run-specific warnings.
    """
    groups = defaultdict(list)
    warnings = []
    for run_id, run in evidence.runs.items():
        groups[
            tuple(run["coverage_s"]),
            run["sample_interval_s"],
            run["export_schema"],
            run["metrics_version"],
        ].append(run_id)
        if run["warnings"]:
            warnings.append(
                Finding(
                    "recorded-coverage/v1",
                    VALIDITY,
                    f"Run {run_id}",
                    " · ".join(run["warnings"]),
                    "",
                    f"runs[id={run_id}].warnings",
                )
            )

    return [
        Finding(
            "recorded-coverage/v1",
            VALIDITY,
            "Runs " + ", ".join(ids) if len(ids) > 1 else f"Run {ids[0]}",
            f"{number(start)}–{number(end)} s coverage, sample interval "
            f"{number(cadence)} s, workbook schema {schema}, metrics version "
            f"{number(version)}.",
            "",
            f"runs[id in {', '.join(ids)}]",
        )
        for ((start, end), cadence, schema, version), ids in groups.items()
    ] + warnings


def _histories(
    evidence: Evidence, key: tuple[str, str], label: str, section: str
) -> tuple[Finding, dict[str, Record]]:
    """Summarise establishment with separate eligible and unavailable runs.

    :param evidence: Recorded milestones and run inventory.
    :param key: Measurement field and basis.
    :param label: Display label for the measurement.
    :param section: Destination report section.
    :return: Consolidated finding and available histories by run.
    """
    histories = {
        run_id: item
        for run_id, milestone in evidence.milestones.items()
        for item in milestone["trajectories"]
        if metric_key(item) == key and item["status"] != "unavailable"
    }
    established = {
        run: row["episodes"] for run, row in histories.items() if row["episodes"]
    }
    onsets = [spans[0]["onset"]["time_s"] for spans in established.values()]
    persistent = sum(
        spans[-1]["end_reason"] == "recording end" for spans in established.values()
    )
    observation = (
        f"Established in {len(established)}/{len(histories)} runs with evidence "
        f"({len(evidence.runs)} included)."
    )
    if onsets:
        observation += (
            f" Sustained onset {_range(onsets)} s. "
            f"{persistent}/{len(established)} established runs reached recording end "
            "with an active span."
        )

    outcomes = defaultdict(list)
    for run in evidence.runs:
        row = histories.get(run)
        if row is None:
            outcomes["Unavailable"].append(run)
            continue

        if row["status"] == "not_sustained":
            outcomes["Crossed without confirmation"].append(run)
        elif row["status"] == "never_attained":
            outcomes["Never reached entry threshold"].append(run)

        spans = row["episodes"]
        if any(span["end_reason"] == "confirmed loss" for span in spans):
            outcomes["Confirmed loss"].append(run)

        if any(span["recovery"] for span in spans):
            outcomes["Recovered"].append(run)
            first, last = spans[0], spans[-1]
            if (
                last["recovery"]
                and last["duration_s"] > first["duration_s"]
                and last["population_sd"] < first["population_sd"]
            ):
                outcomes["Final recovered span longer with lower SD"].append(run)

        if any(span["end_reason"] == "missing data" for span in spans):
            outcomes["Span ended with missing data"].append(run)

    return Finding(
        "experiment-milestone-summary/v1",
        section,
        label,
        observation,
        ". ".join(f"{status} ({', '.join(ids)})" for status, ids in outcomes.items())
        + ("." if outcomes else ""),
        f"milestones[].trajectories[{key[0]}, {key[1]}]",
    ), histories


def _onset(row: Record) -> float:
    """Read the first sustained onset.

    :param row: Trajectory with an established span.
    :return: Onset in simulated seconds.
    """
    return row["episodes"][0]["onset"]["time_s"]


def _spatial_exceptions(
    evidence: Evidence, grouped: dict[str, Record], largest: dict[str, Record]
) -> tuple[list[Finding], list[tuple[str, float]]]:
    """Identify material onset delays and differences in final organisation.

    :param evidence: Recorded milestones and settings.
    :param grouped: Available grouped-fish histories.
    :param largest: Available largest-group histories.
    :return: Spatial findings and delays ordered by magnitude.
    """
    lags = sorted(
        (
            (run, _onset(largest[run]) - _onset(grouped[run]))
            for run in evidence.runs
            if run in grouped
            and run in largest
            and grouped[run]["episodes"]
            and largest[run]["episodes"]
        ),
        key=lambda pair: (-pair[1], pair[0]),
    )
    persistence = evidence.source["milestone_settings"]["persistence_s"]
    delays = []
    findings = []
    if lags:
        values = [lag for _, lag in lags]
        middle = median(values)
        delays = [
            (run, lag)
            for run, lag in lags
            if lag > 0 and (len(lags) == 1 or lag - middle > persistence)
        ]
        exceptional = [
            f"{run} ({number(lag)} s)"
            for run, lag in lags
            if (run, lag) in delays or lag < 0
        ]
        findings.append(
            Finding(
                "joint-spatial-structure/v1",
                AGGREGATION,
                "Onset difference",
                f"Dominant-group onset minus aggregation onset {_range(values)} s "
                f"across {len(lags)} paired runs.",
                f"Noteworthy delays or reversed order: {', '.join(exceptional)}."
                if exceptional
                else "",
                "milestones[].trajectories[grouped_fraction, largest_group_fraction]",
            )
        )

    final_patterns = defaultdict(list)
    settings = evidence.source["milestone_settings"]
    for run, milestone in evidence.milestones.items():
        final = milestone["final_structure"]
        if final is None:
            pattern = "Final structure unavailable"
        elif (1 - final["singletons"] / final["population"]) < settings["aggregation"]:
            pattern = "Below aggregation threshold"
        elif final["largest_group"] / final["population"] < settings["dominant_group"]:
            pattern = "Aggregated across groups without dominance"
        else:
            pattern = "Aggregated with a dominant group"

        final_patterns[pattern].append(run)

    findings.append(
        Finding(
            "joint-spatial-structure/v1",
            AGGREGATION,
            "Final organisation",
            ". ".join(
                f"{pattern} ({', '.join(ids)})"
                for pattern, ids in final_patterns.items()
            )
            + ".",
            "Dominance describes group size, with group identity left for replay.",
            "milestones[].final_structure",
        )
    )
    return findings, delays


def _activity(evidence: Evidence) -> tuple[Finding, Finding | None, str | None]:
    """Consolidate activity and feature one informative candidate episode.

    :param evidence: Recorded dynamics and candidate inventory.
    :return: Activity, selected episode and its run identifier.
    """
    available = {
        run: row
        for run, row in evidence.dynamics.items()
        if row["timeline"] is not None
    }
    rates = {
        run: row["confirmed_lifecycle_per_minute"]
        for run, row in available.items()
        if row["confirmed_lifecycle_per_minute"] is not None
    }
    distribution = ", ".join(f"{run} {number(rate)}" for run, rate in rates.items())
    missing_rates = [run for run in evidence.runs if run not in rates]
    counts = Counter(
        item["status"] for row in evidence.dynamics.values() for item in row["episodes"]
    )
    reintegrations = sum(row["reintegration_count"] for row in available.values())
    activity = Finding(
        "lifecycle-activity/v1",
        DYNAMICS,
        "Candidate activity",
        f"Confirmed structural candidates per minute: {_range(list(rates.values()))} "
        f"({len(rates)}/{len(evidence.runs)} runs with rates). "
        + (f"By run: {distribution}. " if distribution else "")
        + (f"Rates unavailable: {', '.join(missing_rates)}. " if missing_rates else "")
        + f"{reintegrations} linked reintegrations in {len(available)} runs with "
        f"timeline evidence. Across the inventory, {counts['Confirmed']} confirmed, "
        f"{counts['Transient']} transient and {counts['Unverified']} unverified "
        "candidates, including rotation-only candidates.",
        "Candidate episodes may combine multiple timeline rows.",
        "group_dynamics[]",
    )
    candidates = [
        (run, candidate)
        for run, row in evidence.dynamics.items()
        if (candidate := representative_episode(row)) is not None
    ]
    if not candidates:
        return activity, None, None

    # Prefer linked reintegration among confirmed structural candidates.
    run, episode = min(
        candidates,
        key=lambda pair: (
            pair[1]["status"] != "Confirmed",
            not bool(pair[1]["structural_rows"]),
            pair[1]["reintegration_observed"] is not True,
            pair[0],
        ),
    )
    groups = ", ".join(episode["groups"])
    return (
        activity,
        Finding(
            "representative-lifecycle/v1",
            DYNAMICS,
            f"Run {run} · {groups}" if groups else f"Run {run}",
            f"{episode['status']} {episode['kind'].lower()} candidate at "
            f"{number(episode['onset_s'])}–{number(episode['last_evidence_s'])} s. "
            f"{len(episode['structural_rows'])} linked structural rows.",
            "Linked evidence is consistent with fragmentation and reintegration."
            if episode["reintegration_observed"] is True
            else "The candidate marks a potential change in structure or order.",
            f"group_dynamics[run_id={run}].episodes; Event Timeline rows "
            f"{episode['structural_rows'] + episode['rotation_rows']}",
        ),
        run,
    )


def _order_patterns(
    evidence: Evidence, evaluated: dict[str, list[Finding]]
) -> list[Finding]:
    """Summarise paired order and local onset without pooling samples across runs.

    :param evidence: Included run inventory.
    :param evaluated: Rule findings indexed by rule identifier.
    :return: Order-pattern findings and evidence availability.
    """
    labels = (
        "high polarisation and low rotation",
        "low polarisation and high rotation",
        "high polarisation and high rotation",
        "low polarisation and low rotation",
        "intermediate order",
    )
    patterns = defaultdict(list)
    for item in evaluated["contemporaneous-order/v1"]:
        if not any(item.metrics):
            patterns["No paired samples"].append(item.run_id)
            continue

        # Equal counts describe a mixed pattern, with both outcomes retained.
        peak = max(item.metrics)
        leading = [
            label
            for label, count in zip(labels, item.metrics, strict=True)
            if count == peak
        ]
        patterns[" / ".join(leading)].append(item.run_id)

    local = evaluated["local-before-aggregate/v1"]
    eligible = sum(
        item["group_order"] is not None
        and any(
            metric_key(row) == ("rotational_order", "Group-weighted")
            and row["episodes"]
            for row in item["trajectories"]
        )
        for item in evidence.milestones.values()
    )
    return [
        Finding(
            "contemporaneous-order/v1",
            EMERGENCE,
            "Paired sampled order",
            ". ".join(
                f"{pattern} ({', '.join(ids)})" for pattern, ids in patterns.items()
            )
            + ".",
            "The most frequent joint state is identified within each run.",
            "runs[].series[polarisation, rotational_order; Group-weighted]",
        ),
        Finding(
            "local-before-aggregate/v1",
            EMERGENCE,
            "Local rotation",
            f"Individual-group onset preceded group-weighted onset in "
            f"{len(local)}/{eligible} runs with both evidence sources "
            f"({len(evidence.runs)} included)."
            + (f" Runs {', '.join(item.run_id for item in local)}." if local else ""),
            "Changes in contributing groups can also affect the aggregate.",
            " · ".join(item.source for item in local) or "milestones[].group_order",
        ),
    ]


def _characteristics(
    evidence: Evidence, evaluated: dict[str, list[Finding]]
) -> list[Finding]:
    """Select comparable window summaries and material basis disagreements.

    :param evidence: Window records and statistic indices.
    :param evaluated: Rule findings indexed by rule identifier.
    :return: Compact window and basis findings.
    """
    results = list(evaluated["window-metric-availability/v1"])
    for field in ("polarisation", "rotational_order"):
        key = (field, "Group-weighted")
        values = []
        has_statistics = False
        for name in ("Full Run", "Post-Settling"):
            window = evidence.windows[name]
            metric = next(
                (row for row in window["metrics"] if metric_key(row) == key), None
            )
            if metric is None:
                values.append(f"{name}: unavailable")
                continue

            rows = [row for row in metric["runs"] if row["statistics"] is not None]
            stats = metric["across_run_means"]
            if len(evidence.runs) == 1 and rows:
                stats = rows[0]["statistics"]

            if stats is not None:
                has_statistics = True
                spread = (
                    "within-run SD" if len(evidence.runs) == 1 else "SD of run means"
                )
                values.append(
                    f"{name}: mean "
                    f"{number(stats[evidence.statistics['Mean']])}, {spread} "
                    f"{number(stats[evidence.statistics['Population SD']])} "
                    f"({len(rows)}/{len(evidence.runs)} runs)"
                )
            elif rows:
                values.append(
                    f"{name}: cross-run statistics unavailable "
                    f"({len(rows)}/{len(evidence.runs)} contributing runs)"
                )
            else:
                values.append(f"{name}: unavailable")

        if has_statistics:
            scope = f"{field.replace('_', ' ').capitalize()} (Group-weighted, unitless)"
            rule = "window-equal-run-statistics/v1"
            qualifier = next(
                (
                    row.interpretation
                    for row in evaluated[rule]
                    if row.metric_field == field
                    and row.metric_basis == "Group-weighted"
                ),
                "",
            )
            results.append(
                Finding(
                    rule,
                    CHARACTERISTICS,
                    scope,
                    " · ".join(values) + ".",
                    qualifier,
                    f"windows[].metrics[{field}, Group-weighted]",
                )
            )

    # Each window retains its own comparison. A difference in one window
    # need not persist into the other, even if the order of the bases agrees.
    material = defaultdict(list)
    unavailable = []
    comparable_count = 0
    for item in evaluated["matched-order-bases/v1"]:
        if item.selection == "material":
            values = item.metrics
            directions = tuple(
                (left, right) if values[left] > values[right] else (right, left)
                for left, right in ((0, 1), (0, 2), (1, 2))
                if abs(values[left] - values[right]) >= MATERIAL_ORDER_DIFFERENCE
            )
            material[
                item.window,
                item.metric_field,
                directions,
                item.investigation is not None,
            ].append(item)
        elif item.selection == "unmatched":
            unavailable.append(item.scope)

        if item.selection != "unmatched":
            comparable_count += 1

    for items in material.values():
        example = max(items, key=lambda row: max(row.metrics) - min(row.metrics))
        group, individual, population = example.metrics
        others = ", ".join(row.run_id for row in items if row is not example)
        results.append(
            replace(
                example,
                category=CHARACTERISTICS,
                observation=f"Group-weighted {number(group)}, individual-weighted "
                f"{number(individual)}, whole population {number(population)}."
                + (
                    f" Same direction of material differences in runs {others}."
                    if others
                    else ""
                ),
                source=" · ".join(row.source for row in items),
            )
        )

    results.append(
        Finding(
            "matched-order-bases/v1",
            CHARACTERISTICS,
            "Basis comparison coverage",
            f"{comparable_count} run, metric and window comparisons "
            "had matched evidence."
            + (f" Unmatched: {', '.join(unavailable)}." if unavailable else ""),
            "Material differences are shown above where detected.",
            "windows[].metrics[].runs and runs[].series",
        )
    )
    return results


def _investigations(
    evaluated: dict[str, list[Finding]],
    delays: list[tuple[str, float]],
    rotation: dict[str, Record],
    episode_run: str | None,
    characteristics: list[Finding],
    trajectories: list[Finding],
) -> tuple[tuple[Investigation, str], ...]:
    """Select replay and broad reviews with distinct scientific questions.

    :param evaluated: Rule findings indexed by rule identifier.
    :param delays: Material dominance delays in decreasing order.
    :param rotation: Available group-weighted rotation histories.
    :param episode_run: Run of the featured structural episode, if any.
    :param characteristics: Selected window and measurement-basis evidence.
    :param trajectories: Selected examples of contrasting histories.
    :return: Ordered, deduplicated questions with selection reasons.
    """
    items = []
    if delays:
        run, lag = delays[0]
        match = next(
            item
            for item in evaluated["joint-spatial-structure/v1"]
            if item.scope == f"Run {run}"
        )
        if match.investigation:
            items.append(
                (
                    match.investigation,
                    f"Developmental review spanning a {number(lag)} s delay.",
                )
            )

    for run, row in rotation.items():
        intervals = []
        for first, second in zip(row["episodes"], row["episodes"][1:]):
            if first["end_reason"] == "confirmed loss" and second["recovery"]:
                intervals.append(
                    (run, first["end"]["time_s"], second["confirmation"]["time_s"])
                )

        if intervals:
            items.append(
                (
                    Investigation(
                        "What changes in group composition and order accompany the "
                        "interruption and recovery?",
                        1,
                        tuple(intervals),
                    ),
                    "Targeted review of confirmed rotational loss and recovery.",
                )
            )

    if episode_run is not None:
        match = next(
            (
                item.investigation
                for item in evaluated["representative-lifecycle/v1"]
                if item.investigation
                and item.investigation.intervals[0][0] == episode_run
            ),
            None,
        )
        if match:
            items.append(
                (match, "Targeted replay of the featured lifecycle candidate.")
            )

    basis_reviews = [
        row
        for row in characteristics
        if row.rule == "matched-order-bases/v1" and row.investigation
    ]
    if basis_reviews:
        # Prefer the clearest example of internal order differing from
        # whole-population order over smaller variations on the same question.
        strongest = max(basis_reviews, key=lambda row: row.metrics[0] - row.metrics[2])
        items.append(
            (
                strongest.investigation,
                "Broad window review of the strongest internal-to-population "
                "discrepancy meeting the replay rule.",
            )
        )

    for row in trajectories:
        if row.investigation:
            items.append(
                (
                    row.investigation,
                    "Broad comparison of similar means and contrasting histories.",
                )
            )

    return tuple(dict.fromkeys(items))


def synthesise(evidence: Evidence, findings: tuple[Finding, ...]) -> Synthesis:
    """Reduce evaluated rules to experiment-level evidence and meaningful exceptions.

    :param evidence: Validated numerical evidence and historical criteria.
    :param findings: All evaluated interpretation rules.
    :return: Selected findings, questions and full rule provenance.
    """
    evaluated = defaultdict(list)
    for finding in findings:
        evaluated[finding.rule].append(finding)

    grouped, grouped_rows = _histories(
        evidence, ("grouped_fraction", "Spatial structure"), "Grouped fish", AGGREGATION
    )
    largest, largest_rows = _histories(
        evidence,
        ("largest_group_fraction", "Spatial structure"),
        "Largest group",
        AGGREGATION,
    )
    polarisation, _ = _histories(
        evidence,
        ("polarisation", "Group-weighted"),
        "Group-weighted polarisation",
        EMERGENCE,
    )
    rotation, rotation_rows = _histories(
        evidence,
        ("rotational_order", "Group-weighted"),
        "Group-weighted rotational order",
        EMERGENCE,
    )
    spatial, delays = _spatial_exceptions(evidence, grouped_rows, largest_rows)
    characteristics = _characteristics(evidence, evaluated)
    activity, episode, episode_run = _activity(evidence)
    trajectory_candidates = evaluated["similar-means-different-histories/v1"]

    # Rule evaluation orders examples by similarity within each metric.
    trajectories = list(
        {item.metric_field: item for item in reversed(trajectory_candidates)}.values()
    )
    headlines = (
        f"Grouped fish. {grouped.observation}"
        + (
            " Dominant-group timing varied across runs."
            if delays and len(evidence.runs) > 1
            else ""
        ),
        f"Rotational order. {rotation.observation} "
        f"Polarisation. {polarisation.observation}",
    )
    if trajectories:
        headlines += (
            "Developmental histories. Similar averages concealed different timings "
            "or interruptions.",
        )

    selected = (
        evaluated["recorded-conditions/v1"]
        + _coverage(evidence)
        + [grouped, largest]
        + spatial
        + [polarisation, rotation]
        + _order_patterns(evidence, evaluated)
        + characteristics
        + [activity]
        + ([episode] if episode else [])
        + trajectories
    )
    return Synthesis(
        headlines,
        tuple(selected),
        _investigations(
            evaluated, delays, rotation_rows, episode_run, characteristics, trajectories
        ),
        tuple(evaluated),
    )
