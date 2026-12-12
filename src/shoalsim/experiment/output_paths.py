"""Protect experiment sources when choosing destinations for generated files."""

from pathlib import Path

from shoalsim.experiment.models import RunInput


def output_path(destination: Path, runs: tuple[RunInput, ...]) -> Path:
    """Resolve an output destination and reject aliases of experiment sources.

    :param destination: Requested path to a generated file.
    :param runs: Source runs whose original data must be preserved.
    :return: Resolved destination outside the source directories.
    :raises ValueError: The destination could overwrite a run file.
    """
    target = destination.resolve()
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

    return target
