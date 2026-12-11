"""Publish the experiment summary in the legacy CSV presentation format."""

import csv
from io import StringIO
from pathlib import Path

from shoalsim.experiment.models import ExperimentSummary
from shoalsim.experiment.output_paths import output_path
from shoalsim.persistence.write_atomic import write_atomically


def export_summary(summary: ExperimentSummary, destination: Path) -> None:
    """Write an experiment-level summary without replacing any run files.

    :param summary: Complete experiment summary.
    :param destination: CSV path outside the source run directories.
    :raises ValueError: The destination is unsuitable or aliases a run input.
    :raises OSError: The destination cannot be written.
    """
    if destination.suffix.lower() != ".csv":
        raise ValueError("experiment output must end in .csv")

    runs = summary.experiment.runs
    target = output_path(destination, runs)

    stream = StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(
        [
            "Metric",
            *(run.folder.name for run in runs),
            "Mean",
            "Minimum",
            "Maximum",
            "SD",
        ]
    )
    for row in summary.rows:
        # Round for presentation only, after both statistical levels are complete.
        formatted = [f"{value:.4f}" for value in (*row.values, *row.across_runs)]
        writer.writerow([row.label, *formatted])

    write_atomically(target, (stream.getvalue().encode("utf-8"),))
