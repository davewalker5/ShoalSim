/** Defaults, editor labels and validation limits for the simulation parameters. */
export const PARAMETER_GROUPS = [
    {
        title: "Population",
        fields: {
            population: numeric(
                200, "Fish", 1, 500, 0,
                "Number of simulated fish.",
            ),
        },
    },
    {
        title: "Behavioural zones",
        fields: {
            repulsion_radius: numeric(
                1.0, "Repulsion (BL)", 0, 1000, 3,
                "Outer radius of omnidirectional avoidance.",
            ),
            orientation_radius: numeric(
                5.0, "Orientation (BL)", 0, 1000, 3,
                "Outer radius of heading alignment.",
            ),
            attraction_radius: numeric(
                10.0, "Attraction (BL)", 0, 1000, 3,
                "Outer radius of movement towards neighbours.",
            ),
        },
    },
    {
        title: "Movement and perception",
        fields: {
            speed: numeric(
                2.0, "Speed (BL/s)", 0, 100, 3,
                "Normal swimming speed before any escape boost.",
            ),
            turn_rate: numeric(
                90.0, "Max turn (°/s)", 0, 3600, 3,
                "Maximum steering rate before wall reflections.",
            ),
            field_of_view: numeric(
                270.0, "Field of view (°)", 0, 360, 3,
                "Full viewing angle for alignment and attraction. Repulsion sees all directions.",
            ),
            noise: numeric(
                5.0, "Noise (°)", 0, 180, 3,
                "Gaussian angular standard deviation per square root second, before turn limiting.",
            ),
        },
    },
    {
        title: "Environment",
        fields: {
            width: numeric(
                100.0, "Width (BL)", 1, 1000, 3,
                "Horizontal domain extent.",
            ),
            height: numeric(
                65.0, "Height (BL)", 1, 1000, 3,
                "Vertical domain extent.",
            ),
            boundary: choice(
                "Periodic", "Boundary", ["Periodic", "Enclosed"],
                "Wrap at edges or reflect at solid walls.",
            ),
        },
    },
    {
        title: "Predator Avoidance",
        fields: {
            predator_enabled: { value: false, label: "Enable predator" },
            predator_mode: choice(
                "Nearest group", "Pursuit mode", ["Nearest group", "Largest group"],
                "Choose how to select a target among detectable fish.",
            ),
            predator_x_percent: numeric(
                50.0, "Start X (%)", 0, 100, 3,
                "Initial X as a percentage of domain width.",
            ),
            predator_y_percent: numeric(
                50.0, "Start Y (%)", 0, 100, 3,
                "Initial Y as a percentage of domain height.",
            ),
            predator_chase_speed: numeric(
                4.0, "Chase speed (BL/s)", 0, 100, 3,
                "Swimming speed in chase modes.",
            ),
            predator_chase_turn_rate: numeric(
                90.0, "Chase max turn (°/s)", 0, 3600, 3,
                "Maximum steering rate in chase modes.",
            ),
            predator_chase_headings: choice(
                "Aligned", "Chase start heading", ["Random", "Aligned"],
                "Start facing right or use a seeded heading.",
            ),
            predator_chase_radius: numeric(
                20.0, "Search radius (BL)", 0.001, 1000, 3,
                "Distance at which the predator sees fish.",
            ),
            predator_chase_group_distance: numeric(
                5.0, "Group link (BL)", 0, 1000, 3,
                "Connect visible fish within this distance.",
            ),
            predator_chase_interval: numeric(
                0.25, "Target refresh (s)", 0.001, 60, 3,
                "Time between target selections.",
            ),
            predator_detection_radius: numeric(
                10.0, "Detection (BL)", 0.001, 1000, 3,
                "Omnidirectional predator detection radius.",
            ),
            predator_avoidance_weight: numeric(
                3.0, "Max weight", 0, 1000, 3,
                "Maximum predator steering contribution.",
            ),
            predator_avoidance_exponent: numeric(
                1.0, "Response exponent", 0.001, 100, 3,
                "Use 1 for linear or 2 for quadratic.",
            ),
            escape_speed_multiplier: numeric(
                2.0, "Escape speed multiplier", 1, 10, 3,
                "Use 1 to disable the speed boost.",
            ),
            escape_acceleration: numeric(
                4.0, "Escape acceleration (BL/s²)", 0.001, 1000, 3,
                "Maximum speed gain per second.",
            ),
            escape_recovery_timescale: numeric(
                0.0, "Escape recovery time (s)", 0, 60, 3,
                "Time to return to normal speed.",
            ),
        },
    },
    {
        title: "Social Response",
        fields: {
            social_escape_enabled: { value: false, label: "Enable social response" },
            social_speed_threshold: numeric(
                1.2, "Social speed threshold (×)", 1, 10, 3,
                "Minimum neighbour speed as a multiple of normal swimming speed.",
            ),
            social_turn_threshold: numeric(
                30.0, "Social turn threshold (°/s)", 0.001, 18000, 3,
                "Minimum observed turn rate.",
            ),
            social_response_strength: numeric(
                2.0, "Social steering weight", 0, 10, 3,
                "Use zero to disable copying.",
            ),
            social_reaction_latency: numeric(
                0.0, "Social reaction latency (s)", 0, 60, 3,
                "Time a social cue must persist.",
            ),
        },
    },
    {
        title: "Initial conditions",
        fields: {
            headings: choice(
                "Random", "Headings", ["Random", "Aligned"],
                "Start with random headings or all facing right.",
            ),
            seed: numeric(
                42, "Seed", 0, 2147483647, 0,
                "Seed for initial state and noise.",
            ),
        },
    },
    {
        title: "Execution",
        fields: {
            time_step: numeric(
                0.05, "Time step (s)", 0.01, 1, 3,
                "Fixed interval advanced by each model step.",
            ),
        },
    },
];

/** Describe a numeric parameter and the precision shared by editor and presets. */
function numeric(value, label, minimum, maximum, decimals, hint) {
    return { value, label, minimum, maximum, decimals, hint };
}

/** Describe a parameter with a fixed set of model-supported choices. */
function choice(value, label, options, hint) {
    return { value, label, options, hint };
}
