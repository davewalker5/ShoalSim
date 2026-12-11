"""Publish the experiment summary in the legacy CSV presentation format."""

import csv
from io import StringIO
from pathlib import Path

from shoalsim.experiment.models import ExperimentSummary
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

    target = destination.resolve()
    runs = summary.experiment.runs
    for run in runs:
        if target.is_relative_to(run.folder.resolve()):
            raise ValueError(f"output path would replace a run file: {destination}")

        # An input may itself be a symlink pointing outside the run directory.
        sources = (
            run.workbook,
            *(
                run.folder / name
                for name in ("simulation.json", "analysis.json", "recording.json")
            ),
        )
        for source in sources:
            if target == source.resolve() or (
                source.exists() and target.exists() and source.samefile(target)
            ):
                raise ValueError(f"output path would overwrite {source}")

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
