"""Validate, compare and interpret experiment runs from the command line."""

import argparse
import sys

from shoalsim.experiment.comparison import compare_runs
from shoalsim.experiment.milestones import MilestoneSettings
from shoalsim.experiment.models import DEFAULT_THRESHOLD, DEFAULT_WORKBOOK
from shoalsim.experiment.output_paths import output_path
from shoalsim.experiment.report import export_report
from shoalsim.experiment.summary import load_experiment
from shoalsim.interpretation import export_interpretation
from shoalsim.pdf_report import export_pdf


def validate_experiment_arguments(
    parser: argparse.ArgumentParser, options: argparse.Namespace
) -> None:
    """Check experiment mode requirements and incompatible options.

    :param parser: Parser used to report usage errors.
    :param options: Parsed stage and path arguments.
    """
    if options.pdf and not (
        options.experiment and (options.analyse or options.interpretation)
    ):
        parser.error(
            "--pdf requires experiment analysis (--experiment --analyse) "
            "or interpretation (-e -i)"
        )

    analysis_values = (
        options.aggregation_threshold,
        options.dominant_group_threshold,
        options.order_threshold,
        options.order_loss_threshold,
        options.milestone_persistence,
    )
    report_options = options.report_folder is not None or any(
        value is not None for value in analysis_values
    )
    if options.experiment:
        if (
            options.simulate
            or options.list_charts
            or options.chart_png
            or any(
                getattr(options, name) is not None
                for name in (
                    "simulation_preset",
                    "duration",
                    "run_recording",
                    "analysis_preset",
                    "density_chart",
                )
            )
        ):
            parser.error("--experiment cannot be combined with recording operations")

        if options.experiment_folder is None or not (
            options.validate or options.analyse or options.interpretation
        ):
            parser.error(
                "--experiment requires --experiment-folder and one of "
                "--validate, --analyse or --interpretation"
            )

        if options.interpretation:
            if options.validate or options.analyse:
                parser.error(
                    "--interpretation cannot be combined with validation or analysis"
                )

            if any(
                value is not None
                for value in (
                    *analysis_values,
                    options.threshold,
                    options.analysis_spreadsheet,
                )
            ):
                parser.error(
                    "--interpretation uses source settings. Omit analysis options."
                )

            return

        if not options.analyse and report_options:
            parser.error("Report options require --analyse in experiment mode.")

        return

    if (
        options.validate
        or options.interpretation
        or options.experiment_folder is not None
        or options.threshold is not None
        or report_options
    ):
        parser.error("experiment options require --experiment")


def analyse_experiment(options: argparse.Namespace) -> None:
    """Dispatch interpretation or validate runs and export analysis.

    :param options: Validated experiment mode arguments.
    :raises ValueError: An input or report destination is invalid.
    :raises OSError: A directory or output file cannot be accessed.
    """
    report_folder = (
        options.report_folder or options.experiment_folder / "experiment-analysis"
    )
    if options.interpretation:
        output = export_interpretation(report_folder)
        print(f"Saved experiment interpretation to {output}.")
        if options.pdf:
            print(f"Saved experiment PDF to {export_pdf(output)}.")

        return

    threshold = DEFAULT_THRESHOLD if options.threshold is None else options.threshold
    workbook_name = (
        DEFAULT_WORKBOOK
        if options.analysis_spreadsheet is None
        else options.analysis_spreadsheet
    )
    experiment = load_experiment(
        options.experiment_folder,
        workbook_name=workbook_name,
        threshold=threshold,
        comparative=options.analyse,
    )
    print(f"Validated {len(experiment.runs)} run(s) in {options.experiment_folder}.")
    if len(experiment.runs) == 1:
        print("Cross-run comparison requires more than one run.")
    elif options.validate:
        print("Common settings:")
        for name, value in experiment.common_settings.items():
            print(f"  {name} = {value}")

    for name, values in experiment.differing_settings.items():
        details = ", ".join(
            f"{run.folder.name}={value}"
            for run, value in zip(experiment.runs, values, strict=True)
        )
        message = f"{name} differs across runs ({details})"
        if name == "simulation.seed":
            print(message)
        else:
            print(f"Warning: {message}", file=sys.stderr)

    for run in experiment.runs:
        for warning in run.warnings:
            print(f"Warning: {run.workbook}: {warning}", file=sys.stderr)

    if options.analyse:
        requested = {
            "aggregation": options.aggregation_threshold,
            "dominant_group": options.dominant_group_threshold,
            "establishment": options.order_threshold,
            "loss": options.order_loss_threshold,
            "persistence_s": options.milestone_persistence,
        }
        comparison = compare_runs(
            experiment,
            milestone_settings=MilestoneSettings(
                **{
                    name: value
                    for name, value in requested.items()
                    if value is not None
                }
            ),
        )
        report, results = export_report(
            comparison, options.experiment_folder, report_folder
        )
        print(f"Saved experiment report to {report}.")
        print(f"Saved structured results to {results}.")
        if options.pdf:
            output_path(report.with_suffix(".pdf"), experiment.runs)
            print(f"Saved experiment PDF to {export_pdf(report)}.")
