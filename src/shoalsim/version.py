"""Resolve the running ShoalSim software version."""

import tomllib
from importlib.metadata import version
from pathlib import Path


def application_version() -> str:
    """
    Read the project version from source or the installed distribution metadata.

    :return: ShoalSim version declared by the project.
    """
    project_file = Path(__file__).resolve().parents[2] / "pyproject.toml"
    if project_file.is_file():
        with project_file.open("rb") as stream:
            return tomllib.load(stream)["project"]["version"]

    return version("shoal-sim")
