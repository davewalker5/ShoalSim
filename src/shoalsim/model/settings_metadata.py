"""Shared labels and display order for simulation settings."""

from shoalsim.model.configuration import Boundary, Headings, PredatorMode

GROUPS = (
    ("Population", ("population",)),
    (
        "Behavioural zones",
        ("repulsion_radius", "orientation_radius", "attraction_radius"),
    ),
    ("Movement and perception", ("speed", "turn_rate", "field_of_view", "noise")),
    ("Environment", ("width", "height", "boundary")),
    (
        "Predator Avoidance",
        (
            "predator_enabled",
            "predator_mode",
            "predator_x_percent",
            "predator_y_percent",
            "predator_chase_speed",
            "predator_chase_turn_rate",
            "predator_chase_headings",
            "predator_chase_radius",
            "predator_chase_group_distance",
            "predator_chase_interval",
            "predator_detection_radius",
            "predator_avoidance_weight",
            "predator_avoidance_exponent",
            "escape_speed_multiplier",
            "escape_acceleration",
            "escape_recovery_timescale",
        ),
    ),
    (
        "Social Response",
        (
            "social_escape_enabled",
            "social_speed_threshold",
            "social_turn_threshold",
            "social_response_strength",
            "social_reaction_latency",
        ),
    ),
    ("Initial conditions", ("headings", "seed")),
    ("Execution", ("time_step",)),
)
TOGGLES = {
    "predator_enabled": "Enable predator",
    "social_escape_enabled": "Enable social response",
}

CHOICES = {
    "predator_mode": (
        "Pursuit mode",
        PredatorMode,
        "Choose how to select a target among detectable fish.",
    ),
    "predator_chase_headings": (
        "Chase start heading",
        Headings,
        "Start facing right or use a seeded heading.",
    ),
    "boundary": ("Boundary", Boundary, "Wrap at edges or reflect at solid walls."),
    "headings": (
        "Headings",
        Headings,
        "Start with random headings or all facing right.",
    ),
}
