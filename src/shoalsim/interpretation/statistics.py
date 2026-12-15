"""Interpret statistical windows, measurement bases and developmental histories."""

from itertools import combinations
from math import isclose

from shoalsim.interpretation.evidence import (
    Evidence,
    MetricKey,
    Record,
    metric_key,
)
from shoalsim.interpretation.findings import (
    BASES,
    CHARACTERISTICS,
    MATERIAL_ORDER_DIFFERENCE,
    SIMILAR_RUN_MEANS,
    TRAJECTORIES,
    Finding,
    Investigation,
    level,
    number,
)

GROUP_WEIGHTED = "Group-weighted"
BASES_IN_ORDER = (GROUP_WEIGHTED, "Individual-weighted", "Whole population")
ORDER_FIELDS = ("polarisation", "rotational_order")


def _windows(evidence: Evidence) -> dict[str, dict[MetricKey, Record]]:
    """Index source window metrics by field and basis.

    :param evidence: Validated window evidence.
    :return: Source rows keyed by window name and metric identity.
    """
    return {
        name: {metric_key(item): item for item in window["metrics"]}
        for name, window in evidence.windows.items()
    }


def _run_rows(metric: Record) -> dict[str, Record]:
    """Locate the statistic row for each run.

    :param metric: Metric evidence in one selected window.
    :return: Run rows indexed by run identity.
    """
    return {row["run_id"]: row for row in metric["runs"]}


def _stat(values: list[float], name: str, evidence: Evidence) -> float:
    """Resolve an analytical statistic by its declared ordering.

    :param values: Source statistic vector.
    :param name: Statistic to retrieve.
    :param evidence: Recorded ordering.
    :return: Full-precision statistic.
    """
    return values[evidence.statistics[name]]


def _change(before: float, after: float) -> str:
    """Describe direction at numerical precision.

    :param before: Full-run statistic.
    :param after: Post-settling statistic.
    :return: Direction of the descriptive change.
    """
    if isclose(before, after, rel_tol=1e-12, abs_tol=1e-12):
        return "was unchanged"

    return "increased" if after > before else "decreased"


def _window_comparison(
    evidence: Evidence, key: MetricKey, full: Record, settled: Record, comparable: bool
) -> list[Finding]:
    """Compare one metric across the recorded overlapping windows.

    :param evidence: Run identities and statistic ordering.
    :param key: Metric field and basis.
    :param full: Full-run evidence.
    :param settled: Post-settling evidence.
    :param comparable: Whether recorded conditions support cross-run comparison.
    :return: Per-run and experiment-level descriptive findings.
    """
    label = full["measurement"]["label"]
    unit = full["measurement"]["unit"]
    scope = f"{label} ({key[1]}, {unit})"
    source = f"windows[].metrics[{key[0]}, {key[1]}]"
    findings = []
    full_rows, settled_rows = _run_rows(full), _run_rows(settled)
    for run_id in evidence.runs:
        rows = (full_rows[run_id], settled_rows[run_id])
        observations = []
        for window_name, row in zip(("Full Run", "Post-Settling"), rows, strict=True):
            values = row["statistics"]
            statistics = (
                ", ".join(
                    f"{name} {number(_stat(values, name, evidence))}"
                    for name in evidence.statistics
                )
                if values is not None
                else "statistics unavailable"
            )
            observations.append(
                f"{window_name}: {statistics}, {number(row['observation_count'])}/"
                f"{number(row['sample_count'])} selected observations available"
            )

        before, after = (row["statistics"] for row in rows)
        interpretation = ""
        if before is not None and after is not None:
            mean = _change(
                _stat(before, "Mean", evidence), _stat(after, "Mean", evidence)
            )
            sd = _change(
                _stat(before, "Population SD", evidence),
                _stat(after, "Population SD", evidence),
            )
            interpretation = (
                f"The mean {mean} and within-run variability {sd} after settling."
            )
            if any(row["sample_count"] != row["observation_count"] for row in rows):
                interpretation += (
                    " This comparison describes available observations only."
                )

        findings.append(
            Finding(
                "window-run-statistics/v1",
                CHARACTERISTICS,
                f"Run {run_id} · {scope}",
                " · ".join(observations) + ".",
                interpretation,
                f"{source}.runs[run_id={run_id}]",
            )
        )

    full_group = {
        run_id for run_id, row in full_rows.items() if row["statistics"] is not None
    }
    settled_group = {
        run_id for run_id, row in settled_rows.items() if row["statistics"] is not None
    }
    before, after = full["across_run_means"], settled["across_run_means"]
    if before is None and after is None:
        return findings

    summaries = []
    for name, values, group in (
        ("Full Run", before, full_group),
        ("Post-Settling", after, settled_group),
    ):
        if values is None:
            summaries.append(f"{name}: cross-run statistics unavailable")
            continue

        low, high = (_stat(values, stat, evidence) for stat in ("Minimum", "Maximum"))
        summaries.append(
            f"{name}: mean of run means {number(_stat(values, 'Mean', evidence))}, "
            f"range {number(low)}–{number(high)}, spread {number(high - low)}, "
            "population SD of run means "
            f"{number(_stat(values, 'Population SD', evidence))}, "
            f"{len(group)}/{len(evidence.runs)} contributing runs"
        )

    if before is None or after is None or full_group != settled_group:
        conclusion = (
            "A paired comparison requires the same contributing runs in both windows."
        )
    elif not comparable:
        conclusion = (
            "Treat window summaries descriptively given the recorded comparison limits."
        )
    else:
        mean = _change(_stat(before, "Mean", evidence), _stat(after, "Mean", evidence))
        sd = _change(
            _stat(before, "Population SD", evidence),
            _stat(after, "Population SD", evidence),
        )
        conclusion = (
            f"The mean of run means {mean} and between-run variability {sd} after "
            "settling."
        )
        if any(
            row["sample_count"] != row["observation_count"]
            for group_rows in (full_rows, settled_rows)
            for run_id, row in group_rows.items()
            if run_id in full_group
        ):
            conclusion += " The summaries include runs with incomplete observations."

    findings.insert(
        0,
        Finding(
            "window-equal-run-statistics/v1",
            CHARACTERISTICS,
            scope,
            " · ".join(summaries) + ".",
            conclusion,
            f"{source}.across_run_means",
            metric_field=key[0],
            metric_basis=key[1],
        ),
    )
    return findings


def describe_windows(evidence: Evidence, comparable: bool) -> list[Finding]:
    """Report typical levels, extremes and variability across recorded windows.

    :param evidence: Validated source results.
    :param comparable: Whether recorded conditions support cross-run comparison.
    :return: Within-run and equal-run-weighted window comparisons.
    """
    windows = _windows(evidence)
    full, settled = windows["Full Run"], windows["Post-Settling"]
    findings = [
        Finding(
            "overlapping-windows/v1",
            CHARACTERISTICS,
            "Analysis windows",
            f"Post-settling selects samples strictly after "
            f"{number(evidence.source['settling_threshold_s'])} s. The full run "
            "includes these samples.",
            "Settling is an analytical convention. Differences between these "
            "overlapping "
            "windows are descriptive. Each run contributes one mean to cross-run "
            "statistics.",
            "windows[].window, settling_threshold_s, statistics_order",
        )
    ]
    for key in sorted(full.keys() & settled.keys()):
        findings.extend(
            _window_comparison(evidence, key, full[key], settled[key], comparable)
        )

    if full.keys() != settled.keys():
        findings.append(
            Finding(
                "window-metric-availability/v1",
                CHARACTERISTICS,
                "Measurement availability",
                "Only one window contains: "
                + ", ".join(
                    f"{field} ({basis})"
                    for field, basis in sorted(full.keys() ^ settled.keys())
                ),
                "A window comparison requires the measurement in both windows.",
                "windows[].metrics",
            )
        )

    return findings


def _sample_values(
    run: Record, key: MetricKey, start: float | None
) -> dict[float, float]:
    """Select valid source values with their exact recorded timestamps.

    :param run: Source run and series.
    :param key: Field and measurement basis.
    :param start: Exclusive selection boundary in seconds, if any.
    :return: Values indexed by recorded time.
    """
    series = next((item for item in run["series"] if metric_key(item) == key), None)
    if series is None:
        return {}

    return {
        time: value
        for time, value in zip(series["times"], series["values"], strict=True)
        if value is not None and (start is None or time > start)
    }


def _basis_finding(
    evidence: Evidence, run_id: str, field: str, window: str, rows: list[Record | None]
) -> Finding:
    """Contrast order measures on matched sample support.

    :param evidence: Source trajectories and effective thresholds.
    :param run_id: Recorded run identifier.
    :param field: Order field shared by the three bases.
    :param window: Recorded analysis window.
    :param rows: Matching statistics rows in measurement basis order.
    :return: Basis comparison or a coverage limitation.
    """
    means = [
        _stat(row["statistics"], "Mean", evidence)
        if row is not None and row["statistics"] is not None
        else None
        for row in rows
    ]
    source = (
        f"windows[{window}].metrics[{field}].runs[run_id={run_id}], "
        f"runs[id={run_id}].series"
    )
    scope = f"Run {run_id} · {window} · {field.replace('_', ' ').capitalize()}"
    observation = (
        ", ".join(
            f"{basis} {number(value)} "
            f"({number(row['observation_count'])}/{number(row['sample_count'])} "
            "available)"
            if row is not None
            else f"{basis} unavailable"
            for basis, value, row in zip(BASES_IN_ORDER, means, rows, strict=True)
        )
        + "."
    )
    run = evidence.runs[run_id]
    start = evidence.windows[window]["window"]["start_s"]
    by_basis = [_sample_values(run, (field, basis), start) for basis in BASES_IN_ORDER]
    if None in means or not (
        by_basis[0].keys() == by_basis[1].keys() == by_basis[2].keys()
    ):
        return Finding(
            "matched-order-bases/v1",
            BASES,
            scope,
            observation,
            "A qualitative basis comparison requires valid measurements at the same "
            "timestamps.",
            source,
            selection="unmatched",
            run_id=run_id,
        )

    group, individual, population = means
    settings = evidence.source["milestone_settings"]
    high, low = settings["establishment"], settings["loss"]
    grouped = _sample_values(run, ("grouped_fraction", "Spatial structure"), start)
    matched = grouped.keys() & by_basis[0].keys()
    if matched:
        aggregated = sum(grouped[time] >= settings["aggregation"] for time in matched)
        observation += (
            f" Grouped fraction met its threshold at {aggregated}/{len(matched)} "
            "matched samples."
        )

    messages = []
    investigation = None
    if (
        level(group, high, low) == "high"
        and level(population, high, low) == "low"
        and group - population >= MATERIAL_ORDER_DIFFERENCE
    ):
        messages.append(
            "Strong internal group order had a weak whole-population counterpart."
        )
        first, last = min(by_basis[0]), max(by_basis[0])
        investigation = Investigation(
            "Compare spatial organisation and group contributions to "
            f"{field.replace('_', ' ')} "
            f"in the {window.lower()} window.",
            2,
            ((run_id, first, last),),
        )

    weighted_difference = individual - group
    if abs(weighted_difference) >= MATERIAL_ORDER_DIFFERENCE:
        size = "Larger" if weighted_difference > 0 else "Smaller"
        messages.append(f"{size} groups may have contributed stronger order.")

    if max(means) - min(means) < MATERIAL_ORDER_DIFFERENCE:
        messages.append("Order was similar across the three measurement bases.")

    if not messages:
        messages.append(
            "The reported means describe how order differs across measurement bases."
        )

    return Finding(
        "matched-order-bases/v1",
        BASES,
        scope,
        observation,
        " ".join(messages),
        source,
        investigation,
        selection=(
            "material"
            if max(means) - min(means) >= MATERIAL_ORDER_DIFFERENCE
            else "similar"
        ),
        run_id=run_id,
        metrics=tuple(means),
        metric_field=field,
        window=window,
    )


def compare_measurements(evidence: Evidence) -> list[Finding]:
    """Compare order measured on the same run, window and temporal support.

    :param evidence: Source measurements and aggregation trajectories.
    :return: Evidence-based measurement basis comparisons.
    """
    findings = []
    for window, metrics in _windows(evidence).items():
        for field in ORDER_FIELDS:
            bases = [
                _run_rows(metrics[field, basis]) if (field, basis) in metrics else {}
                for basis in BASES_IN_ORDER
            ]
            for run_id in evidence.runs:
                rows = [basis.get(run_id) for basis in bases]
                findings.append(_basis_finding(evidence, run_id, field, window, rows))

    return findings


def _history(trajectory: Record | None) -> tuple[tuple[float, str, bool], ...]:
    """Describe milestone history without interpolating time samples.

    :param trajectory: Source trajectory milestone history.
    :return: Onsets and interruption types for established spans.
    """
    return (
        tuple(
            (item["onset"]["time_s"], item["end_reason"], item["recovery"])
            for item in trajectory["episodes"]
        )
        if trajectory
        else ()
    )


def _history_text(history: tuple[tuple[float, str, bool], ...]) -> str:
    """Summarise developmental timing and terminations for a comparison.

    :param history: Established span signatures.
    :return: Concise history text.
    """
    return (
        " · ".join(
            f"{'recovery' if recovers else 'onset'} {number(time)} s, {reason}"
            for time, reason, recovers in history
        )
        or "no confirmed establishment"
    )


def _trajectory_pairs(evidence: Evidence, field: str, metric: Record) -> list[Finding]:
    """Find similar-means runs whose established histories differ meaningfully.

    :param evidence: Validated experiment measurements and milestones.
    :param field: Group-weighted order field.
    :param metric: Full-run window statistics for the field.
    :return: Up to two closest-mean pairs with differing developmental histories.
    """
    rows = _run_rows(metric)
    histories = {
        run_id: _history(
            next(
                (
                    item
                    for item in evidence.milestones[run_id]["trajectories"]
                    if metric_key(item) == (field, GROUP_WEIGHTED)
                ),
                None,
            )
        )
        for run_id in evidence.runs
    }
    means = {
        run_id: _stat(row["statistics"], "Mean", evidence)
        for run_id, row in rows.items()
        if row["statistics"] is not None
        and row["sample_count"] == row["observation_count"]
    }
    pairs = []
    persistence = evidence.source["milestone_settings"]["persistence_s"]
    for left, right in combinations(sorted(means), 2):
        difference = abs(means[left] - means[right])
        if difference > SIMILAR_RUN_MEANS:
            continue

        earlier, later = histories[left], histories[right]
        differs = tuple(span[1:] for span in earlier) != tuple(
            span[1:] for span in later
        ) or (earlier and later and abs(earlier[0][0] - later[0][0]) > persistence)
        if differs:
            pairs.append((difference, left, right))

    return [
        Finding(
            "similar-means-different-histories/v1",
            TRAJECTORIES,
            f"Runs {left} and {right} · {metric['measurement']['label']} "
            f"({GROUP_WEIGHTED})",
            f"Full-run means {number(means[left])} and {number(means[right])} "
            f"(difference {number(difference)}). Run {left}: "
            f"{_history_text(histories[left])}. "
            f"Run {right}: {_history_text(histories[right])}.",
            "Similar means coexist with different observed developmental histories.",
            f"windows[Full Run].metrics[{field}, {GROUP_WEIGHTED}], "
            f"milestones[{left}, {right}]",
            Investigation(
                f"Compare {metric['measurement']['label'].lower()} and spatial "
                "trajectories "
                f"for runs {left} and {right}.",
                1,
                tuple(
                    (run_id, *evidence.runs[run_id]["coverage_s"])
                    for run_id in (left, right)
                ),
            ),
            metric_field=field,
        )
        for difference, left, right in sorted(pairs)[:2]
    ]


def describe_trajectories(evidence: Evidence, comparable: bool) -> list[Finding]:
    """Describe observed endpoints and distinguish means from temporal histories.

    :param evidence: Validated source runs and milestones.
    :param comparable: Whether recorded coverage supports cross-run comparisons.
    :return: Simple trajectory descriptors and selected matched run comparisons.
    """
    findings = []
    for run_id, run in evidence.runs.items():
        for field in (*ORDER_FIELDS, "grouped_fraction", "largest_group_fraction"):
            basis = GROUP_WEIGHTED if field in ORDER_FIELDS else "Spatial structure"
            samples = _sample_values(run, (field, basis), None)
            if not samples:
                continue

            first, last = min(samples), max(samples)
            findings.append(
                Finding(
                    "trajectory-endpoints/v1",
                    TRAJECTORIES,
                    f"Run {run_id} · {field.replace('_', ' ').capitalize()}",
                    f"{len(samples)} valid samples. First {number(samples[first])} at "
                    f"{number(first)} s, last {number(samples[last])} at "
                    f"{number(last)} s. "
                    "Observed range "
                    f"{number(min(samples.values()))}–{number(max(samples.values()))}.",
                    "",
                    f"runs[id={run_id}].series[{field}, {basis}]",
                )
            )

    if comparable and len(evidence.runs) > 1:
        full = _windows(evidence)["Full Run"]
        for field in ORDER_FIELDS:
            if (field, GROUP_WEIGHTED) in full:
                findings.extend(
                    _trajectory_pairs(evidence, field, full[field, GROUP_WEIGHTED])
                )

    return findings
