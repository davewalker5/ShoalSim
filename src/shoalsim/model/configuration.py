"""Validated model settings and the portable run configuration format."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path

MODEL_VERSION = 1
UNITS = {
    "distance": "BL",
    "speed": "BL/s",
    "angle": "degrees",
    "turn_rate": "degrees/s",
    "time": "s",
}


class Boundary(StrEnum):
    """Supported domain edge rules."""

    PERIODIC = "Periodic"
    ENCLOSED = "Enclosed"


class Headings(StrEnum):
    """Supported initial heading distributions."""

    RANDOM = "Random"
    ALIGNED = "Aligned"


class PredatorMode(StrEnum):
    """Local pursuit target selection policies."""

    NEAREST = "Nearest group"
    LARGEST = "Largest group"


@dataclass(frozen=True)
class NumericControl:
    """Range, precision and description shared by validation and the editor."""

    label: str
    minimum: int | float
    maximum: int | float
    decimals: int
    tooltip: str


NUMERIC_CONTROLS = {
    "population": NumericControl("Fish", 1, 500, 0, "Number of simulated fish."),
    "repulsion_radius": NumericControl(
        "Repulsion (BL)", 0, 1000, 3, "Outer radius of omnidirectional avoidance."
    ),
    "orientation_radius": NumericControl(
        "Orientation (BL)", 0, 1000, 3, "Outer radius of heading alignment."
    ),
    "attraction_radius": NumericControl(
        "Attraction (BL)", 0, 1000, 3, "Outer radius of movement towards neighbours."
    ),
    "speed": NumericControl(
        "Speed (BL/s)", 0, 100, 3, "Normal swimming speed before any escape boost."
    ),
    "turn_rate": NumericControl(
        "Max turn (°/s)", 0, 3600, 3, "Maximum steering rate before wall reflections."
    ),
    "field_of_view": NumericControl(
        "Field of view (°)",
        0,
        360,
        3,
        "Full viewing angle for alignment and attraction. "
        "Repulsion sees all directions.",
    ),
    "noise": NumericControl(
        "Noise (°)",
        0,
        180,
        3,
        "Gaussian angular standard deviation per square root second, "
        "before turn limiting.",
    ),
    "width": NumericControl("Width (BL)", 1, 1000, 3, "Horizontal domain extent."),
    "height": NumericControl("Height (BL)", 1, 1000, 3, "Vertical domain extent."),
    "seed": NumericControl(
        "Seed", 0, 2**31 - 1, 0, "Seed for initial state and noise."
    ),
    "predator_x_percent": NumericControl(
        "Start X (%)", 0, 100, 3, "Initial X as a percentage of domain width."
    ),
    "predator_y_percent": NumericControl(
        "Start Y (%)", 0, 100, 3, "Initial Y as a percentage of domain height."
    ),
    "predator_detection_radius": NumericControl(
        "Detection (BL)", 0.001, 1000, 3, "Omnidirectional predator detection radius."
    ),
    "predator_avoidance_weight": NumericControl(
        "Max weight", 0, 1000, 3, "Maximum predator steering contribution."
    ),
    "predator_avoidance_exponent": NumericControl(
        "Response exponent", 0.001, 100, 3, "Use 1 for linear or 2 for quadratic."
    ),
    "predator_chase_speed": NumericControl(
        "Chase speed (BL/s)", 0, 100, 3, "Swimming speed in chase modes."
    ),
    "predator_chase_turn_rate": NumericControl(
        "Chase max turn (°/s)", 0, 3600, 3, "Maximum steering rate in chase modes."
    ),
    "predator_chase_radius": NumericControl(
        "Search radius (BL)",
        0.001,
        1000,
        3,
        "Distance at which the predator sees fish.",
    ),
    "predator_chase_group_distance": NumericControl(
        "Group link (BL)", 0, 1000, 3, "Connect visible fish within this distance."
    ),
    "predator_chase_interval": NumericControl(
        "Target refresh (s)", 0.001, 60, 3, "Time between target selections."
    ),
    "escape_speed_multiplier": NumericControl(
        "Escape speed multiplier", 1, 10, 3, "Use 1 to disable the speed boost."
    ),
    "escape_acceleration": NumericControl(
        "Escape acceleration (BL/s²)", 0.001, 1000, 3, "Maximum speed gain per second."
    ),
    "escape_recovery_timescale": NumericControl(
        "Escape recovery time (s)", 0, 60, 3, "Time to return to normal speed."
    ),
    "social_speed_threshold": NumericControl(
        "Social speed threshold (×)",
        1,
        10,
        3,
        "Minimum neighbour speed as a multiple of normal swimming speed.",
    ),
    "social_turn_threshold": NumericControl(
        "Social turn threshold (°/s)", 0.001, 18000, 3, "Minimum observed turn rate."
    ),
    "social_response_strength": NumericControl(
        "Social steering weight", 0, 10, 3, "Use zero to disable copying."
    ),
    "social_reaction_latency": NumericControl(
        "Social reaction latency (s)", 0, 60, 3, "Time a social cue must persist."
    ),
    "time_step": NumericControl(
        "Time step (s)", 0.01, 1, 3, "Fixed interval advanced by each model step."
    ),
}


@dataclass(frozen=True)
class Configuration:
    """Illustrative settings in BL, seconds and degrees."""

    population: int = 200
    repulsion_radius: float = 1.0
    orientation_radius: float = 5.0
    attraction_radius: float = 10.0
    speed: float = 2.0
    turn_rate: float = 90.0
    field_of_view: float = 270.0
    noise: float = 5.0
    width: float = 100.0
    height: float = 65.0
    boundary: Boundary = Boundary.PERIODIC
    headings: Headings = Headings.RANDOM
    seed: int = 42
    time_step: float = 0.05
    predator_enabled: bool = False
    predator_x_percent: float = 50.0
    predator_y_percent: float = 50.0
    predator_detection_radius: float = 10.0
    predator_avoidance_weight: float = 3.0
    predator_avoidance_exponent: float = 1.0
    predator_mode: PredatorMode = PredatorMode.NEAREST
    predator_chase_headings: Headings = Headings.ALIGNED
    predator_chase_speed: float = 4.0
    predator_chase_turn_rate: float = 90.0
    predator_chase_radius: float = 20.0
    predator_chase_group_distance: float = 5.0
    predator_chase_interval: float = 0.25
    escape_speed_multiplier: float = 2.0
    escape_acceleration: float = 4.0
    social_escape_enabled: bool = False
    social_speed_threshold: float = 1.2
    social_turn_threshold: float = 30.0
    social_response_strength: float = 2.0
    social_reaction_latency: float = 0.0
    escape_recovery_timescale: float = 0.0

    @property
    def social_response_enabled(self) -> bool:
        """Return whether fish can copy an observed escape movement."""
        # P5 needs a speed boost to produce an observable cue. A zero steering
        # weight disables both copying the heading and accelerating in response.
        return (
            self.social_escape_enabled
            and self.escape_speed_enabled
            and self.social_response_strength > 0
        )

    @property
    def escape_speed_enabled(self) -> bool:
        """Return whether fish can accelerate in response to a predator."""
        # The boost is relative to normal swimming speed, so stationary fish
        # still stay in place. A multiplier of one keeps the normal speed.
        return (
            self.predator_enabled
            and self.escape_speed_multiplier > 1
            and self.speed > 0
        )

    @property
    def escape_speed(self) -> float:
        """Return the maximum escape swimming speed in BL/s."""
        return self.speed * self.escape_speed_multiplier

    def __post_init__(self) -> None:
        """
        Validate bounds, editor precision and ordered zone radii.

        :raises ValueError: A setting falls outside the supported model inputs.
        """
        if type(self.predator_enabled) is not bool:
            raise ValueError("Predator enabled must be true or false.")

        if type(self.social_escape_enabled) is not bool:
            raise ValueError("Social escape enabled must be true or false.")

        if not isinstance(self.predator_mode, PredatorMode) or not isinstance(
            self.predator_chase_headings, Headings
        ):
            raise ValueError("Choose a supported predator mode and initial heading.")

        # Presets use the same ranges and precision as the settings editor so
        # opening a preset cannot silently round or clamp its values.
        for name, control in NUMERIC_CONTROLS.items():
            value = getattr(self, name)
            valid_types = (int, float) if control.decimals else (int,)
            if (
                type(value) not in valid_types
                or not control.minimum <= value <= control.maximum
            ):
                raise ValueError(
                    f"{control.label} must be between {control.minimum} and "
                    f"{control.maximum}."
                )

            if round(value, control.decimals) != value:
                raise ValueError(
                    f"{control.label} supports {control.decimals} decimal places."
                )

        # The radii mark successive outer edges. Equal radii leave an empty
        # zone, so a run can omit that schooling response.
        if (
            not self.repulsion_radius
            <= self.orientation_radius
            <= self.attraction_radius
        ):
            raise ValueError("Zone radii must increase from repulsion to attraction.")

        if not isinstance(self.boundary, Boundary) or not isinstance(
            self.headings, Headings
        ):
            raise ValueError("Choose a supported boundary and initial heading mode.")

    def to_json(self) -> str:
        """
        Encode this configuration with its model version and units.

        :return: JSON text.
        """
        return (
            json.dumps(
                {
                    "model_version": MODEL_VERSION,
                    "units": UNITS,
                    "parameters": asdict(self),
                },
                indent=2,
            )
            + "\n"
        )

    @classmethod
    def from_json(cls, content: str) -> Configuration:
        """
        Decode current or legacy settings, using defaults for newer fields.

        :param content: JSON text.
        :return: Validated model settings.
        :raises ValueError: The document or its settings are invalid.
        """
        data = json.loads(content)
        if (
            not isinstance(data, dict)
            or type(data.get("model_version")) is not int
            or data["model_version"] != MODEL_VERSION
            or data.get("units") != UNITS
        ):
            raise ValueError("Unsupported model version or units.")

        # Accept the complete set of fields from each supported stage. Older
        # files can omit later settings, but incomplete sets can hide mistakes.
        parameters = data.get("parameters")
        fields = asdict(DEFAULTS).keys()
        stage_four_fields = fields - {"escape_recovery_timescale"}
        stage_three_fields = stage_four_fields - {"social_reaction_latency"}
        stage_two_fields = {
            name for name in stage_three_fields if not name.startswith("social_")
        }
        stage_one_fields = stage_two_fields - {
            "escape_speed_multiplier",
            "escape_acceleration",
        }
        legacy_fields = {
            name for name in stage_one_fields if not name.startswith("predator_")
        }
        if not isinstance(parameters, dict):
            raise ValueError(
                "The configuration must contain the complete parameter set."
            )

        if parameters.keys() not in (
            fields,
            stage_four_fields,
            stage_three_fields,
            stage_two_fields,
            stage_one_fields,
            legacy_fields,
        ):
            raise ValueError(
                "The configuration must contain the complete parameter set."
            )

        # Presets store choices as text. Restore the model's named choices
        # before applying the same validation as settings entered in the editor.
        parameters["boundary"] = Boundary(parameters["boundary"])
        parameters["headings"] = Headings(parameters["headings"])
        if "predator_mode" in parameters:
            parameters["predator_mode"] = PredatorMode(parameters["predator_mode"])
            parameters["predator_chase_headings"] = Headings(
                parameters["predator_chase_headings"]
            )

        # Stage 1 of predator avoidance used constant fish speeds even with an
        # active predator.
        if parameters.get("predator_enabled") is True:
            parameters.setdefault("escape_speed_multiplier", 1.0)

        return cls(**parameters)

    @classmethod
    def load(cls, path: Path) -> Configuration:
        """
        Read and validate a JSON run configuration.

        :param path: Configuration file.
        :return: Validated model settings.
        :raises OSError: Reading fails.
        :raises ValueError: The file is invalid.
        """
        return cls.from_json(path.read_text(encoding="utf-8"))


DEFAULTS = Configuration()
