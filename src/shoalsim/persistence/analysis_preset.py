"""Portable JSON settings for recorded-run analysis."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from shoalsim.analysis.measurement import DEFAULT_ENCOUNTER_DISTANCE
from shoalsim.analysis.rotational_events import RotationalSettings
from shoalsim.model.configuration import NUMERIC_CONTROLS
from shoalsim.model.spatial import DEFAULT_GROUP_DISTANCE
from shoalsim.persistence.recording import MAX_SNAPSHOTS
from shoalsim.persistence.write_atomic import write_atomically

MAX_DISTANCE = NUMERIC_CONTROLS["width"].maximum + NUMERIC_CONTROLS["height"].maximum
DEFAULT_TRAJECTORY_DURATION = 2.0
DEFAULT_GRID_SIZE = 128
MAX_GRID_SIZE = 128


@dataclass(frozen=True)
class AnalysisPreset:
    """Editable distances, trajectory duration and density grid and interval."""

    encounter_distance: float = DEFAULT_ENCOUNTER_DISTANCE
    group_distance: float = DEFAULT_GROUP_DISTANCE
    trajectory_duration: float = DEFAULT_TRAJECTORY_DURATION
    grid_columns: int = DEFAULT_GRID_SIZE
    grid_rows: int = DEFAULT_GRID_SIZE
    start_sample: int = 1
    end_sample: int = MAX_SNAPSHOTS
    rotational_order: RotationalSettings = RotationalSettings()

    def __post_init__(self) -> None:
        """Validate all fields before applying any of them."""
        for label, value, minimum, maximum, types in (
            (
                "Encounter threshold",
                self.encounter_distance,
                0,
                MAX_DISTANCE,
                (int, float),
            ),
            ("Group distance", self.group_distance, 0, MAX_DISTANCE, (int, float)),
            ("Trajectory duration", self.trajectory_duration, 0.01, 60.0, (int, float)),
            ("Grid columns", self.grid_columns, 1, MAX_GRID_SIZE, (int,)),
            ("Grid rows", self.grid_rows, 1, MAX_GRID_SIZE, (int,)),
            ("Start sample", self.start_sample, 1, MAX_SNAPSHOTS, (int,)),
            ("End sample", self.end_sample, 1, MAX_SNAPSHOTS, (int,)),
        ):
            if type(value) not in types or not minimum <= value <= maximum:
                raise ValueError(f"{label} must be between {minimum} and {maximum}.")

        if not isinstance(self.rotational_order, RotationalSettings):
            raise ValueError("Choose valid rotational order detection settings.")

        if self.start_sample > self.end_sample:
            raise ValueError("The end sample must be at or after the start sample.")

    @classmethod
    def load(cls, path: Path, *, last_sample: int = MAX_SNAPSHOTS) -> AnalysisPreset:
        """
        Read a validated preset, defaulting omitted endpoints to the full range.

        :param path: JSON analysis preset.
        :param last_sample: Default end sample if the preset omits it.
        :return: Validated settings.
        :raises OSError: The preset could not be read.
        :raises ValueError: The preset is invalid.
        """
        data = json.loads(path.read_text(encoding="utf-8"))
        if (
            not isinstance(data, dict)
            or data.get("file_type") != "shoalsim-analysis-preset"
            or type(data.get("schema_version")) is not int
            or data["schema_version"] != 1
        ):
            raise ValueError("Choose a supported ShoalSim analysis preset.")

        settings = data.get("settings")
        expected = asdict(cls()).keys()
        required = expected - {"start_sample", "end_sample", "rotational_order"}
        if (
            not isinstance(settings, dict)
            or not required <= settings.keys() <= expected
        ):
            raise ValueError(
                "The preset must contain all non-interval analysis settings."
            )

        options = {"end_sample": last_sample} | settings
        if "rotational_order" in options:
            rotation = options["rotational_order"]
            if (
                not isinstance(rotation, dict)
                or rotation.keys() != asdict(RotationalSettings()).keys()
            ):
                raise ValueError(
                    "The preset must contain all rotational order settings."
                )

            options["rotational_order"] = RotationalSettings(**rotation)

        return cls(**options)

    def save(self, path: Path) -> None:
        """Save the preset as JSON, replacing the destination atomically.

        :param path: Destination JSON file.
        :raises OSError: The preset could not be saved.
        """
        write_atomically(path, (self.to_json().encode("utf-8"),))

    def to_json(self) -> str:
        """Encode the preset as versioned JSON."""
        return (
            json.dumps(
                {
                    "file_type": "shoalsim-analysis-preset",
                    "schema_version": 1,
                    "settings": asdict(self),
                },
                indent=2,
            )
            + "\n"
        )
