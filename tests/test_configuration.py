"""Checks for validated model settings and their portable representation."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from shoalsim.model.configuration import DEFAULTS, Boundary, Configuration, Headings


def test_configuration_round_trip(tmp_path: Path) -> None:
    """
    Preserve seed, enum choices and settings through the public file interface.

    :param tmp_path: Isolated test directory.
    """
    config = replace(
        DEFAULTS, boundary=Boundary.ENCLOSED, headings=Headings.ALIGNED, seed=0
    )
    path = tmp_path / "run.json"
    path.write_text(config.to_json(), encoding="utf-8")
    assert Configuration.load(path) == config


@pytest.mark.parametrize(
    "settings",
    [
        {"population": True},
        {"population": 0},
        {"speed": float("nan")},
        {"time_step": 0},
        {"time_step": 0.0101},
        {"repulsion_radius": 6},
        {"field_of_view": 361},
        {"width": 0},
        {"seed": -1},
    ],
)
def test_invalid_settings(settings: dict[str, int | float]) -> None:
    """
    Reject invalid numeric bounds, precision, ordering and types.

    :param settings: Settings that violate the supported configuration.
    """
    with pytest.raises(ValueError):
        replace(DEFAULTS, **settings)


@pytest.mark.parametrize("field", ["model_version", "units", "parameters"])
def test_incompatible_file_schema(field: str) -> None:
    """
    Stop loading before invalid metadata reaches the model.

    :param field: Required JSON field to corrupt.
    """
    data = json.loads(DEFAULTS.to_json())
    data[field] = None
    with pytest.raises(ValueError):
        Configuration.from_json(json.dumps(data))
