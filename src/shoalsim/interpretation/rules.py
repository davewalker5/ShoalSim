"""Evaluate deterministic interpretation rules against recorded experiment evidence.

The interpret function takes validated evidence from analysis-results.json and
returns an ordered tuple of findings. It uses the analysis settings and
milestone criteria recorded with the experiment, so the findings reflect the
thresholds and sampling used to produce the source results.

Evaluation starts with run coverage, settings and warnings. Each run is then
assessed for spatial aggregation, dominant-group formation and collective
order. The rules distinguish an initial threshold crossing from a sustained
span, and distinguish confirmed loss and recovery from missing observations
or the end of a recording. Joint order uses polarisation and rotation measured
at the same timestamps. Recorded group events can show whether rotation was
established locally before it was established in the group-weighted measure.

Experiment-level rules describe lifecycle candidates and milestone outcomes.
The statistics module contributes comparisons across time windows, measurement
bases and developmental histories. Matching recording conditions support
descriptive comparisons across runs, with a change in simulation seed allowed.

Each finding carries a versioned rule identifier, an observation, a qualified
interpretation and an evidence locator. Some also identify a question and an
interval for replay. Evaluation uses the supplied analysis evidence alone.
The synthesis stage selects and consolidates findings for the report, while
replay lets the investigator examine group identity and physical circumstances.
"""

from collections import Counter
from itertools import chain

from shoalsim.interpretation.evidence import Evidence, Record, metric_key
from shoalsim.interpretation.findings import (
    AGGREGATION,
    DYNAMICS,
    EMERGENCE,
    STABILITY,
    SUMMARY,
    VALIDITY,
    Finding,
    Investigation,
    level,
    number,
)
from shoalsim.interpretation.statistics import (
    compare_measurements,
    describe_trajectories,
    describe_windows,
)

GROUPED = "grouped_fraction"
LARGEST = "largest_group_fraction"
ROTATION = "rotational_order"
POLARISATION = "polarisation"

JOINT_ORDER = (
    ("high", "low", "predominantly aligned collective movement"),
    ("low", "high", "predominantly rotational collective movement (milling)"),
    ("low", "low", "limited evidence of either form of collective order"),
    ("high", "high", "potentially mixed or complex collective order"),
)


def _validity(evidence: Evidence) -> list[Finding]:
    """Assess recorded conditions and flag limits on comparison.

    :param evidence: Validated analytical results.
    :return: Run inventory, comparison qualification and run-level evidence.
    """
    validation = evidence.source["validation"]
    differing = validation["differing_settings"]
    excluded = validation["excluded_runs"]
    if len(evidence.runs) == 1:
        comparison = "The single included run supports individual interpretation."
    elif comparable(evidence):
        comparison = (
            "The recorded settings, coverage and sampling support descriptive "
            "comparison of the included runs."
        )
    else:
        comparison = (
            "Cross-run results are descriptive. Differences in recorded settings, "
            "coverage, sampling, workbook versions or warnings affect comparability."
        )

    differences = " · ".join(
        f"{name} ({
            ', '.join(
                f'{run_id}={value}'
                for run_id, value in zip(evidence.runs, values, strict=True)
            )
        })"
        for name, values in sorted(differing.items())
    )
    findings = [
        Finding(
            "recorded-conditions/v1",
            VALIDITY,
            "Experiment",
            f"Included {len(evidence.runs)} run(s) ({', '.join(evidence.runs)}). "
            f"Recorded exclusions: {', '.join(map(str, excluded)) or 'none'}. "
            f"Differing settings: {differences or 'none'}.",
            f"{comparison} The planned run inventory and design intent require "
            "experiment context.",
            "validation.run_order, validation.excluded_runs, "
            "validation.differing_settings",
        )
    ]
    for run_id, run in evidence.runs.items():
        start, end = run["coverage_s"]
        findings.append(
            Finding(
                "recorded-coverage/v1",
                VALIDITY,
                f"Run {run_id}",
                f"Coverage {number(start)}–{number(end)} s ({number(end - start)} s). "
                f"Nominal sample interval {number(run['sample_interval_s'])} s. "
                f"Workbook export schema {run['export_schema']}, metrics version "
                f"{run['metrics_version']}. Warnings: "
                f"{' · '.join(run['warnings']) or 'none'}.",
                "",
                f"runs[id={run_id}], {run['sources']['workbook']}",
            )
        )

    return findings


def comparable(evidence: Evidence) -> bool:
    """Check whether run coverage and recorded conditions match except for seed.

    :param evidence: Recorded validation context.
    :return: Whether stronger descriptive comparisons are supported.
    """
    settings = evidence.source["validation"]["differing_settings"]

    # Seed changes are compatible with descriptive comparisons when runs share
    # recording coverage, sampling cadence and measurement definitions.
    signatures = {
        (
            tuple(run["coverage_s"]),
            run["sample_interval_s"],
            run["export_schema"],
            run["metrics_version"],
        )
        for run in evidence.runs.values()
    }
    return (
        set(settings) <= {"simulation.seed"}
        and len(signatures) == 1
        and all(
            not run["warnings"]
            and run["sample_interval_s"] is not None
            and run["metrics_version"] is not None
            for run in evidence.runs.values()
        )
    )


def _time(point: Record | None) -> str:
    """Render a milestone timestamp and its workbook row.

    :param point: Sample coordinates or unavailable evidence.
    :return: Human-readable source coordinates.
    """
    if point is None:
        return "none"

    return f"{number(point['time_s'])} s (row {point['row']})"


def _milestone(run_id: str, trajectory: Record) -> Finding:
    """Distinguish first attainment from persistent establishment.

    :param run_id: Recorded run identifier.
    :param trajectory: Source milestone history for one measurement.
    :return: Milestone finding with historical criteria.
    """
    field, basis = metric_key(trajectory)
    label = trajectory["measurement"]["label"]
    category = AGGREGATION if field in (GROUPED, LARGEST) else EMERGENCE
    first = trajectory["first"]
    episode = next(iter(trajectory["episodes"]), None)
    status = {
        "unavailable": "The measurement was unavailable.",
        "never_attained": "Available samples stayed below the establishment threshold.",
        "not_sustained": "A threshold crossing occurred without confirmed "
        "establishment.",
        "established": "The measurement met the recorded establishment criterion.",
    }[trajectory["status"]]
    investigation = None

    # An early crossing can precede the start of the first sustained span.
    if episode and first["time_s"] < episode["onset"]["time_s"]:
        status += " The initial crossing did not persist through confirmation."
        investigation = Investigation(
            f"Examine {label.lower()} between first crossing and sustained onset.",
            intervals=((run_id, first["time_s"], episode["confirmation"]["time_s"]),),
        )

    return Finding(
        "recorded-establishment/v1",
        category,
        f"Run {run_id} · {label} ({basis})",
        f"First crossing {_time(first)}. Sustained onset "
        f"{_time(episode['onset'] if episode else None)}. Confirmation "
        f"{_time(episode['confirmation'] if episode else None)}. "
        f"Entry ≥ {number(trajectory['threshold'])}, loss < "
        f"{number(trajectory['loss_threshold'])}. "
        f"{trajectory['valid_samples']} valid and "
        f"{trajectory['unavailable_samples']} unavailable samples.",
        status,
        f"milestones[run_id={run_id}].trajectories[{field}, {basis}], "
        f"{trajectory['sheet']} · {trajectory['column']}",
        investigation,
    )


def _stability(run_id: str, trajectory: Record) -> Finding:
    """Describe span duration, variation, termination and confirmed recovery.

    :param run_id: Recorded run identifier.
    :param trajectory: Source history containing established spans.
    :return: Evidence and follow-up for the observed spans.
    """
    field, basis = metric_key(trajectory)
    label = trajectory["measurement"]["label"]
    episodes = trajectory["episodes"]
    spans = [
        f"{_time(span['onset'])} to {_time(span['end'])}, "
        f"duration {number(span['duration_s'])} s, SD {number(span['population_sd'])}, "
        f"{span['end_reason']}"
        + (
            f" at {_time(span['loss_confirmation'])}"
            if span["loss_confirmation"]
            else ""
        )
        + (
            f", recovery confirmed at {_time(span['confirmation'])}"
            if span["recovery"]
            else ""
        )
        for span in episodes
    ]
    final = episodes[-1]
    conclusions = {
        "recording end": "The final span remained established through the last sample.",
        "confirmed loss": "The final span ended with confirmed loss.",
        "missing data": "Unavailable observations ended the final span.",
    }
    conclusion = conclusions[final["end_reason"]]
    investigation = None

    # Replay covers the gap from each interruption through confirmation
    # of the next established span.
    if len(episodes) > 1:
        first = episodes[0]
        duration_change = final["duration_s"] - first["duration_s"]
        sd_change = final["population_sd"] - first["population_sd"]
        conclusion += (
            f" Final minus first span duration was {number(duration_change)} s and "
            f"population SD changed by {number(sd_change)}."
        )
        if final["recovery"] and duration_change > 0 and sd_change < 0:
            conclusion += (
                " The recovered span showed greater observed persistence and lower "
                "variation."
            )

        investigation = Investigation(
            "Compare group composition and order around interruptions in "
            f"{label.lower()}.",
            1,
            tuple(
                (run_id, earlier["end"]["time_s"], later["confirmation"]["time_s"])
                for earlier, later in zip(episodes, episodes[1:])
            ),
        )

    return Finding(
        "established-spans/v1",
        STABILITY,
        f"Run {run_id} · {label} ({basis})",
        f"{len(spans)} established span(s). " + " · ".join(spans) + ".",
        f"{conclusion} Continuity of group identity or membership requires "
        "group-level evidence.",
        f"milestones[run_id={run_id}].trajectories[{field}, {basis}].episodes",
        investigation,
    )


def _onset(trajectory: Record | None) -> float | None:
    """Return the first sustained onset supported by confirmation.

    :param trajectory: Available history, if exported.
    :return: Onset in seconds or None.
    """
    if trajectory and trajectory["episodes"]:
        return trajectory["episodes"][0]["onset"]["time_s"]

    return None


def _spatial_samples(
    run: Record, grouped_threshold: float, largest_threshold: float
) -> tuple[int, int, int]:
    """Count contemporaneous evidence of aggregation and dominance.

    :param run: Spatial trajectories in the source run.
    :param grouped_threshold: Historical aggregation entry threshold.
    :param largest_threshold: Historical dominant-group entry threshold.
    :return: Available pairs, grouped without dominance, and grouped with dominance.
    """
    paired = {}
    for series in run["series"]:
        field, basis = metric_key(series)
        if basis == "Spatial structure":
            paired[field] = {
                time: value
                for time, value in zip(series["times"], series["values"], strict=True)
                if value is not None
            }

    grouped, largest = paired.get(GROUPED, {}), paired.get(LARGEST, {})

    # Compare simultaneous observations. Fish can aggregate across several
    # groups without any one group reaching the dominance threshold.
    matched = grouped.keys() & largest.keys()
    aggregated = [time for time in matched if grouped[time] >= grouped_threshold]
    dominant = sum(largest[time] >= largest_threshold for time in aggregated)
    return len(matched), len(aggregated) - dominant, dominant


def _aggregation(
    run: Record, milestones: Record, trajectories: dict[str, Record]
) -> Finding:
    """Relate grouped and largest-group evidence within a run.

    :param run: Source recording context.
    :param milestones: Final structure and threshold evidence.
    :param trajectories: Milestone histories indexed by field.
    :return: Spatial organisation evidence and interpretation.
    """
    run_id = run["id"]
    grouped, largest = trajectories.get(GROUPED), trajectories.get(LARGEST)
    grouped_onset, largest_onset = _onset(grouped), _onset(largest)
    final = milestones["final_structure"]
    observation = []
    conclusions = []
    investigation = None
    if grouped_onset is not None and largest_onset is not None:
        lag = largest_onset - grouped_onset
        observation.append(
            f"Dominant-group onset minus aggregation onset was {number(lag)} s."
        )
        if lag > 0:
            conclusions.append(
                "Aggregation met its criterion before dominant-group formation."
            )
            investigation = Investigation(
                "Follow group identities between aggregation and dominant-group "
                "onset to see how groups contribute to the largest-group fraction.",
                1,
                ((run_id, grouped_onset, largest_onset),),
            )
        elif lag < 0:
            conclusions.append(
                "Dominant-group formation met its criterion before aggregation."
            )
        else:
            conclusions.append("Both criteria had the same sustained onset.")

    if grouped and largest:
        paired, distributed, dominant = _spatial_samples(
            run, grouped["threshold"], largest["threshold"]
        )
        if paired:
            observation.append(
                f"Of {paired} paired spatial samples, {distributed} reached only the "
                f"aggregation threshold and {dominant} reached both thresholds."
            )
            if distributed:
                conclusions.append(
                    "Samples reaching only the aggregation threshold are consistent "
                    "with aggregation distributed across groups."
                )

    if final:
        population = final["population"]
        fraction = (population - final["singletons"]) / population
        largest_fraction = final["largest_group"] / population
        observation.append(
            f"Final structure at {_time(final)} comprised {final['groups']} group(s) "
            f"and {final['singletons']} singleton(s) in {population} fish. "
            f"Grouped fraction {number(fraction)}, largest fraction "
            f"{number(largest_fraction)}."
        )
        if grouped and largest:
            if fraction < grouped["threshold"]:
                conclusions.append(
                    "Most fish were ungrouped at the final sample, consistent with "
                    "relatively dispersed organisation."
                    if final["singletons"] > population / 2
                    else "The final sample fell below the aggregation criterion."
                )
            elif largest_fraction < largest["threshold"]:
                conclusions.append("Final aggregation was distributed across groups.")
            else:
                conclusions.append(
                    "Final aggregation included a group meeting the dominant fraction."
                )

    # Loss of dominance during sustained aggregation suggests a change in
    # group organisation while much of the population remained grouped.
    if grouped and largest and grouped["episodes"] and largest["episodes"]:
        if any(
            aggregate["onset"]["time_s"]
            <= dominant["end"]["time_s"]
            <= aggregate["end"]["time_s"]
            and dominant["end_reason"] == "confirmed loss"
            for aggregate in grouped["episodes"]
            for dominant in largest["episodes"]
        ):
            conclusions.append(
                "The dominant fraction fell below its criterion during an established "
                "aggregation span, consistent with changing organisation while fish "
                "remained grouped."
            )

    return Finding(
        "joint-spatial-structure/v1",
        AGGREGATION,
        f"Run {run_id}",
        " ".join(observation)
        or "Paired establishment or final structure evidence is unavailable.",
        " ".join(conclusions),
        f"milestones[run_id={run_id}].final_structure and spatial trajectories",
        investigation,
    )


def _joint_order(
    run: Record, trajectories: dict[str, Record], settings: Record
) -> Finding:
    """Classify order only on contemporaneous, available pairs of samples.

    :param run: Source trajectories.
    :param trajectories: Group-weighted and spatial histories indexed by field.
    :param settings: Historical establishment and loss thresholds.
    :return: Joint sample counts and relative onset evidence.
    """
    run_id = run["id"]
    series = {metric_key(item): item for item in run["series"]}
    paired = []
    for field in (POLARISATION, ROTATION):
        item = series.get((field, "Group-weighted"))
        paired.append(
            {
                time: value
                for time, value in zip(item["times"], item["values"], strict=True)
                if value is not None
            }
            if item
            else {}
        )

    alignment, rotation = paired

    # Joint order requires alignment and rotation at the same instant. This
    # classification describes a sample independently of span persistence.
    counts = Counter(
        (
            level(alignment[time], settings["establishment"], settings["loss"]),
            level(rotation[time], settings["establishment"], settings["loss"]),
        )
        for time in alignment.keys() & rotation.keys()
    )
    total = sum(counts.values())
    observations = [
        f"{count}/{total} paired samples with {left} polarisation and {right} rotation"
        for left, right, _ in JOINT_ORDER
        if (count := counts[left, right])
    ]
    classified = sum(counts[left, right] for left, right, _ in JOINT_ORDER)
    if total > classified:
        observations.append(
            f"{total - classified}/{total} pairs had intermediate order"
        )

    conclusions = [
        f"{meaning.capitalize()} is consistent with {counts[left, right]}/{total} "
        "paired samples."
        for left, right, meaning in JOINT_ORDER
        if counts[left, right]
    ]
    for field in (POLARISATION, ROTATION):
        onset = _onset(trajectories.get(field))
        if onset is not None:
            for spatial, label in (
                (GROUPED, "aggregation"),
                (LARGEST, "dominant-group formation"),
            ):
                spatial_onset = _onset(trajectories.get(spatial))
                if spatial_onset is not None:
                    observations.append(
                        f"{field.replace('_', ' ')} onset minus {label} onset "
                        f"{number(onset - spatial_onset)} s"
                    )

    return Finding(
        "contemporaneous-order/v1",
        EMERGENCE,
        f"Run {run_id} · Group-weighted order",
        " · ".join(observations) + "."
        if observations
        else "No available paired order samples.",
        " ".join(conclusions),
        f"runs[id={run_id}].series and corresponding milestones",
        run_id=run_id,
        metrics=(
            counts["high", "low"],
            counts["low", "high"],
            counts["high", "high"],
            counts["low", "low"],
            total - classified,
        ),
    )


def _local_rotation(
    run_id: str, milestones: Record, rotation: Record | None
) -> Finding | None:
    """Compare local and group-weighted rotation establishment timing.

    :param run_id: Recorded run identifier.
    :param milestones: Recorded local group-order event evidence.
    :param rotation: Aggregate rotation history.
    :return: Earlier local establishment evidence when supported.
    """
    aggregate = _onset(rotation)
    group_order = milestones["group_order"]
    if aggregate is None or group_order is None:
        return None

    # Rotation can establish in an individual group before it establishes
    # in the group-weighted measure for the run.
    events = [
        event
        for event in group_order["events"]
        if event["kind"] == "Rotational Order Established"
        and event["onset_s"] < aggregate
    ]
    if not events:
        return None

    first = min(events, key=lambda event: (event["onset_s"], event["row"]))
    group, onset = first["group"], first["onset_s"]
    return Finding(
        "local-before-aggregate/v1",
        STABILITY,
        f"Run {run_id} · {group}",
        f"Individual group rotation began at {number(onset)} s (confirmed "
        f"{number(first['confirmation_s'])} s), before group-weighted onset at "
        f"{number(aggregate)} s under the respective criteria.",
        "Earlier local rotation is consistent with development within groups. Changes "
        "in the set of contributing groups can also change the aggregate.",
        f"milestones[run_id={run_id}].group_order, Event Timeline row {first['row']}",
        Investigation(
            "Track local order and group composition before aggregate establishment.",
            2,
            ((run_id, onset, aggregate),),
        ),
        run_id=run_id,
    )


def _episode_findings(
    run_id: str, episode: Record, milestones: Record
) -> list[Finding]:
    """Describe a selected episode and nearby aggregate milestones.

    :param run_id: Recorded run identifier.
    :param episode: Selected source candidate episode.
    :param milestones: Run-level measured establishment and interruption history.
    :return: One finding per group with a shared episode replay question.
    """
    start, end = episode["inspection_start_s"], episode["inspection_end_s"]
    groups = ", ".join(episode["groups"]) or "the groups involved"
    measurements = sorted(
        episode["measurements"],
        key=lambda item: (item["time_s"], item["group"], item["row"]),
    )
    nearby = []

    # Milestones inside the replay interval show what else was happening in
    # the run around the candidate episode.
    for trajectory in milestones["trajectories"]:
        label = trajectory["measurement"]["label"]
        for span in trajectory["episodes"]:
            points = [("recovery" if span["recovery"] else "onset", span["onset"])]
            if span["loss_confirmation"]:
                points.append(("loss onset", span["end"]))

            nearby.extend(
                f"{label} {phase} at {_time(point)}"
                for phase, point in points
                if start <= point["time_s"] <= end
            )

    boundary = (
        " Replay is bounded by the first or last recorded sample."
        if episode["starts_at_recording_boundary"]
        or episode["ends_at_recording_boundary"]
        else ""
    )
    interpretation = (
        "The linked lifecycle evidence is consistent with temporary fragmentation "
        "and subsequent reintegration."
        if episode["status"] == "Confirmed" and episode["reintegration_observed"]
        else "The candidate describes a potential change in group structure or order."
    )
    if nearby:
        interpretation += (
            " The replay interval also contains "
            + " · ".join(nearby)
            + ". These milestones establish temporal proximity."
        )

    findings = []

    # Use measurements for the group named in each row. The episode context
    # and replay interval apply to all groups involved.
    for group in episode["groups"] or (None,):
        values = [
            f"{item['group']} at {number(item['time_s'])} s had {item['fish']} fish "
            f"(polarisation {number(item['polarisation'])}, rotation "
            f"{number(item['rotation'])}, Groups row {item['row']})"
            for item in measurements
            if item["group"] == group
        ]
        findings.append(
            Finding(
                "representative-lifecycle/v1",
                DYNAMICS,
                f"Run {run_id} · {group}" if group is not None else f"Run {run_id}",
                f"{episode['status']} {episode['kind'].lower()} candidate from "
                f"{number(episode['onset_s'])} to "
                f"{number(episode['last_evidence_s'])} s. "
                f"{len(episode['structural_rows'])} linked structural rows and "
                f"{len(episode['rotation_rows'])} rotation rows across the episode."
                + (" " + " · ".join(values) + "." if values else ""),
                f"{interpretation}{boundary} Use replay to check the physical "
                "circumstances and continuity of membership.",
                f"group_dynamics[run_id={run_id}].episodes, Event Timeline rows "
                f"{episode['structural_rows'] + episode['rotation_rows']}",
                Investigation(
                    f"Check the circumstances and membership of {groups} during "
                    f"the {episode['kind'].lower()} candidate.",
                    1 if episode["status"] == "Confirmed" else 2,
                    ((run_id, start, end),),
                ),
            )
        )

    return findings


def representative_episode(run: Record) -> Record | None:
    """Select the source recommendation or the strongest available fallback.

    :param run: Recorded dynamics for a single run.
    :return: Selected candidate, if any.
    """
    if run["recommended"] is not None:
        return run["recommended"]

    return min(
        run["episodes"],
        key=lambda item: (
            ("Confirmed", "Transient", "Unverified").index(item["status"]),
            item["onset_s"],
            item["kind"],
            item["groups"],
        ),
        default=None,
    )


def _dynamics(evidence: Evidence) -> list[Finding]:
    """Describe candidate activity while keeping raw observations separate.

    :param evidence: Source lifecycle runs and milestones.
    :return: Per-run counts, representative episodes and activity comparison.
    """
    findings = []
    rates = {}
    for run_id in evidence.runs:
        run = evidence.dynamics[run_id]
        rate = run["confirmed_lifecycle_per_minute"]
        counts = Counter(item["status"] for item in run["episodes"])
        if rate is not None:
            rates[run_id] = rate

        rows = len(run["timeline"]) if run["timeline"] is not None else None
        findings.append(
            Finding(
                "lifecycle-activity/v1",
                DYNAMICS,
                f"Run {run_id}",
                f"{number(rows)} raw structural rows, including "
                f"{number(run['initial_observations'])} initial observations. "
                "Confirmed structural candidates "
                f"{number(run['confirmed_lifecycle_count'])} "
                f"({number(rate)} per minute), with "
                f"{number(run['reintegration_count'])} "
                "linked reintegrations across the candidate inventory. All candidate "
                "statuses "
                f"(including rotation-only candidates): {counts['Confirmed']} "
                "confirmed, "
                f"{counts['Transient']} transient, {counts['Unverified']} unverified.",
                "Activity rates describe confirmed lifecycle candidates per recorded "
                "minute.",
                f"group_dynamics[run_id={run_id}]"
                + (f", recording {run['recording']}" if run["recording"] else ""),
            )
        )

        candidate = representative_episode(run)
        if candidate is not None:
            findings.extend(
                _episode_findings(run_id, candidate, evidence.milestones[run_id])
            )

    if len(rates) > 1:
        low, high = min(rates.values()), max(rates.values())
        minima = ", ".join(run_id for run_id, rate in rates.items() if rate == low)
        maxima = ", ".join(run_id for run_id, rate in rates.items() if rate == high)
        findings.append(
            Finding(
                "lifecycle-rate-range/v1",
                DYNAMICS,
                "Experiment",
                f"Rates ranged from {number(low)} ({minima}) to {number(high)} "
                f"({maxima}) "
                "confirmed candidates per minute across "
                f"{len(rates)}/{len(evidence.runs)} runs.",
                "Descriptive rates account for recording duration. Recorded coverage "
                "and settings "
                "affect the basis for comparing activity.",
                "group_dynamics[].confirmed_lifecycle_per_minute",
            )
        )

    return findings


def _synthesis(evidence: Evidence) -> list[Finding]:
    """Summarise attainment, onset and stability across the observed runs.

    :param evidence: Recorded milestone histories and lifecycle evidence.
    :return: Experiment-level statements with explicit denominators.
    """
    results = []
    fields = (
        (GROUPED, "Aggregation"),
        (LARGEST, "Dominant-group formation"),
        (POLARISATION, "Group-weighted polarisation"),
        (ROTATION, "Group-weighted rotational order"),
    )
    for field, label in fields:
        observed = [
            trajectory
            for run_id in evidence.runs
            for trajectory in evidence.milestones[run_id]["trajectories"]
            if trajectory["measurement"]["field"] == field
            and trajectory["status"] != "unavailable"
        ]

        # Count runs with established spans, loss or recovery. Repeated events
        # within one run contribute only once to each outcome.
        established = [item for item in observed if item["episodes"]]
        onsets = [_onset(item) for item in established]
        persistent = sum(
            item["episodes"][-1]["end_reason"] == "recording end"
            for item in established
        )
        losses = sum(
            any(span["end_reason"] == "confirmed loss" for span in item["episodes"])
            for item in established
        )
        recoveries = sum(
            any(span["recovery"] for span in item["episodes"]) for item in established
        )
        count = len(evidence.runs)
        onset_text = (
            " Observed sustained onset spanned "
            f"{number(min(onsets))}–{number(max(onsets))} s."
            if len(onsets) > 1
            else f" Sustained onset occurred at {number(onsets[0])} s."
            if onsets
            else ""
        )
        outcome = (
            "These counts cover the included runs. Establishment, loss and recovery "
            "are determined by the thresholds for this measurement and how long the "
            "recorded values meet them."
        )

        # Highlight onset differences that exceed the persistence duration when
        # the runs are comparable and all finish with an established span.
        if (
            comparable(evidence)
            and len(onsets) > 1
            and persistent == count
            and max(onsets) - min(onsets)
            > evidence.source["milestone_settings"]["persistence_s"]
        ):
            outcome = (
                "Establishment timing differed by more than the persistence duration. "
                "All included runs had an established span at recording end."
            )

        results.append(
            Finding(
                "experiment-milestone-summary/v1",
                SUMMARY,
                label,
                f"Established in {len(established)}/{count} included runs. Evidence "
                f"available in {len(observed)}/{count}. Of the {len(established)} "
                f"established runs, {persistent} had a span active at the last sample, "
                f"{losses} had confirmed loss and {recoveries} had confirmed recovery."
                f"{onset_text}",
                outcome,
                f"milestones[].trajectories[{field}]",
            )
        )

    active = [
        run
        for run in evidence.dynamics.values()
        if run["confirmed_lifecycle_count"] is not None
    ]
    active_count = sum(run["confirmed_lifecycle_count"] > 0 for run in active)
    results.append(
        Finding(
            "experiment-dynamics-summary/v1",
            SUMMARY,
            "Group dynamics",
            f"Confirmed structural activity in "
            f"{active_count}/{len(evidence.runs)} "
            "included runs. Lifecycle evidence available for "
            f"{len(active)}/{len(evidence.runs)}.",
            "Use the selected candidates to investigate how the measured organisation "
            "evolved.",
            "group_dynamics[].confirmed_lifecycle_count",
        )
    )
    return results


def interpret(evidence: Evidence) -> tuple[Finding, ...]:
    """Generate deterministic rule findings without accessing source recordings.

    :param evidence: Validated structured analysis evidence.
    :return: Ordered findings across the interpretation guide sections.
    """
    findings = _validity(evidence)
    for run_id, run in evidence.runs.items():
        milestones = evidence.milestones[run_id]
        trajectories = {
            metric_key(item)[0]: item
            for item in milestones["trajectories"]
            if metric_key(item)[1] in ("Group-weighted", "Spatial structure")
        }
        for trajectory in trajectories.values():
            findings.append(_milestone(run_id, trajectory))
            if trajectory["episodes"]:
                findings.append(_stability(run_id, trajectory))

        findings.append(_aggregation(run, milestones, trajectories))
        findings.append(
            _joint_order(run, trajectories, evidence.source["milestone_settings"])
        )
        local = _local_rotation(run_id, milestones, trajectories.get(ROTATION))
        if local is not None:
            findings.append(local)

    return tuple(
        chain(
            findings,
            _dynamics(evidence),
            describe_windows(evidence, comparable(evidence)),
            compare_measurements(evidence),
            describe_trajectories(evidence, comparable(evidence)),
            _synthesis(evidence),
        )
    )
