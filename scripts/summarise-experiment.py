"""Summarise the Population sheets of numbered ShoalSim experiment runs."""

import argparse
import csv
import math
from pathlib import Path
from statistics import mean, pstdev
from zipfile import BadZipFile

from openpyxl import load_workbook
from openpyxl.utils.exceptions import InvalidFileException

TIME_COLUMN = "Simulation time (s)"
METRICS = (
    ("Polarisation", "Group-weighted polarisation (unitless)"),
    ("Rotational Order", "Group-weighted rotational order (unitless)"),
    (
        "Nearest Neighbour Distance",
        "Group-weighted mean nearest-neighbour distance (BL)",
    ),
)
RUNS = ("01", "02", "03", "04", "05")


def statistics(values):
    """Return the mean, minimum, maximum and population SD of the values."""
    return mean(values), min(values), max(values), pstdev(values)


def read_run(path, threshold):
    """Read and summarise the metric samples after the threshold."""
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        if "Population" not in workbook.sheetnames:
            raise ValueError(f"{path}: missing Population sheet")

        # Use the group-weighted measures because the same sheet also reports
        # individual-weighted versions of these metrics.
        rows = workbook["Population"].values
        headers = next(rows, ())
        required = (TIME_COLUMN, *(column for _, column in METRICS))
        missing = [column for column in required if column not in headers]
        if missing:
            raise ValueError(f"{path}: missing columns: {', '.join(missing)}")

        time_index, *metric_indices = [headers.index(column) for column in required]
        samples = [[] for _ in METRICS]
        for row_number, row in enumerate(rows, start=2):
            time = row[time_index]
            if time is None and all(value is None for value in row):
                continue

            if type(time) not in (int, float) or not math.isfinite(time):
                raise ValueError(f"{path}: invalid simulation time in row {row_number}")

            # Treat the threshold as the end of the initial settling period.
            # Only samples strictly later than that boundary count.
            if time <= threshold:
                continue

            for index, values in zip(metric_indices, samples):
                value = row[index]

                # A blank metric cell is a missing observation. Counting it as
                # zero would distort that metric's summary for the run.
                if value is None:
                    continue

                if type(value) not in (int, float) or not math.isfinite(value):
                    raise ValueError(
                        f"{path}: invalid {headers[index]} in row {row_number}"
                    )

                values.append(value)

        for (_, column), values in zip(METRICS, samples):
            if not values:
                raise ValueError(f"{path}: no {column} samples after {threshold:g} s")

        # Keep each metric's four statistics together in the same order as the
        # report rows, so a row can retrieve the same statistic from every run.
        return [value for values in samples for value in statistics(values)]
    finally:
        workbook.close()


def main():
    """Parse arguments and write the experiment summary as CSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "experiment_dir",
        nargs="?",
        type=Path,
        default=Path("."),
        help="directory containing runs 01–05 (default: current directory)",
    )
    parser.add_argument(
        "--spreadsheet",
        default="analysis.xlsx",
        help="workbook name in each run directory (default: %(default)s)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=120,
        help="sample time must exceed this value in seconds (default: %(default)s)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("results.csv"),
        help="CSV output path relative to the working directory (default: %(default)s)",
    )
    args = parser.parse_args()
    if not math.isfinite(args.threshold):
        parser.error("--threshold must be finite")

    if not args.spreadsheet or Path(args.spreadsheet).name != args.spreadsheet:
        parser.error("--spreadsheet must be a filename")

    labels = [
        label
        for metric, _ in METRICS
        for label in (
            f"Mean {metric}",
            f"Minimum {metric}",
            f"Maximum {metric}",
            f"{metric} SD",
        )
    ]
    try:
        run_stats = {}
        for run in RUNS:
            folder = args.experiment_dir / run
            if folder.is_dir():
                workbook_path = folder / args.spreadsheet
                if args.output.resolve() == workbook_path.resolve():
                    raise ValueError(f"output path would overwrite {workbook_path}")

                run_stats[run] = read_run(workbook_path, args.threshold)

        if not run_stats:
            raise ValueError(f"{args.experiment_dir}: no run folders numbered 01–05")

        with args.output.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                [
                    "Metric",
                    *(f"B{run}" for run in RUNS),
                    "Mean",
                    "Minimum",
                    "Maximum",
                    "SD",
                ]
            )

            # Keep the report's run columns fixed. Each available run contributes
            # one value to each row's summary, giving every run equal weight
            # regardless of how many samples it contains.
            for index, label in enumerate(labels):
                values = [
                    run_stats[run][index] if run in run_stats else None for run in RUNS
                ]

                # Use the same population SD convention as within each run.
                # Divide the variance by the number of available runs.
                summary = statistics([value for value in values if value is not None])

                # Round for display only, after the run and experiment statistics
                # have been calculated at full precision.
                formatted_values = [
                    f"{value:.4f}" if value is not None else ""
                    for value in (*values, *summary)
                ]
                writer.writerow([label, *formatted_values])
    except (OSError, ValueError, BadZipFile, InvalidFileException) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
