/** Validate model settings and exchange simulation presets with the desktop. */

import { PARAMETER_GROUPS } from "./parameters.js";

const MODEL_VERSION = 1;
const UNITS = Object.freeze({
    distance: "BL",
    speed: "BL/s",
    angle: "degrees",
    turn_rate: "degrees/s",
    time: "s",
});

const FIELDS = PARAMETER_GROUPS.flatMap(({ fields }) => Object.entries(fields));
export const DEFAULTS = Object.freeze(Object.fromEntries(
    FIELDS.map(([name, field]) => [name, field.value]),
));

const CURRENT_FIELDS = Object.keys(DEFAULTS);
const STAGE_FOUR = CURRENT_FIELDS.filter(name => name !== "escape_recovery_timescale");
const STAGE_THREE = STAGE_FOUR.filter(name => name !== "social_reaction_latency");
const STAGE_TWO = STAGE_THREE.filter(name => !name.startsWith("social_"));
const STAGE_ONE = STAGE_TWO.filter(
    name => name !== "escape_speed_multiplier" && name !== "escape_acceleration",
);
const LEGACY_FIELDS = STAGE_ONE.filter(name => !name.startsWith("predator_"));

/** Validate a complete set of settings and return an immutable copy. */
export function validateConfiguration(parameters) {
    if (!hasFields(parameters, CURRENT_FIELDS)) {
        throw new Error("The configuration must contain the complete parameter set.");
    }

    for (const [name, field] of FIELDS) {
        validateField(parameters[name], field);
    }

    const { repulsion_radius, orientation_radius, attraction_radius } = parameters;
    if (repulsion_radius > orientation_radius || orientation_radius > attraction_radius) {
        throw new Error("Zone radii must increase from repulsion to attraction.");
    }

    return Object.freeze({ ...parameters });
}

/** Check an input against the choices, range and precision of its field. */
function validateField(value, field) {
    const { label, options, minimum, maximum, decimals } = field;
    if (options) {
        if (!options.includes(value)) {
            throw new Error(`Choose a supported value for ${label}.`);
        }

        return;
    }

    if (typeof field.value === "boolean") {
        if (typeof value !== "boolean") {
            throw new Error(`${label} must be true or false.`);
        }

        return;
    }

    if (!Number.isFinite(value) || value < minimum || value > maximum) {
        throw new Error(`${label} must be between ${minimum} and ${maximum}.`);
    }

    if (Number(value.toFixed(decimals)) !== value) {
        throw new Error(`${label} supports ${decimals} decimal places.`);
    }
}

/** Check whether an object contains exactly the recognised fields. */
function hasFields(value, names) {
    return value !== null && typeof value === "object" && !Array.isArray(value)
        && Object.keys(value).length === names.length
        && names.every(name => Object.hasOwn(value, name));
}

/** Decode current or legacy presets, applying only their simulation settings. */
export function readPreset(content) {
    let preset;
    try {
        preset = JSON.parse(content);
    } catch {
        throw new Error("The preset is not valid JSON.");
    }

    if (preset?.model_version !== MODEL_VERSION
        || !hasFields(preset.units, Object.keys(UNITS))
        || Object.entries(UNITS).some(([name, unit]) => preset.units[name] !== unit)) {
        throw new Error("Unsupported model version or units.");
    }

    const { parameters } = preset;
    const stages = [CURRENT_FIELDS, STAGE_FOUR, STAGE_THREE, STAGE_TWO,
        STAGE_ONE, LEGACY_FIELDS];
    if (!stages.some(fields => hasFields(parameters, fields))) {
        throw new Error("The preset must contain a recognised set of simulation parameters.");
    }

    const settings = { ...DEFAULTS, ...parameters };
    if (parameters.predator_enabled && !Object.hasOwn(parameters, "escape_speed_multiplier")) {
        // The first desktop predator presets used constant fish speeds.
        settings.escape_speed_multiplier = 1;
    }

    return validateConfiguration(settings);
}

/** Encode validated model settings in the desktop's versioned JSON format. */
export function writePreset(parameters) {
    const preset = {
        model_version: MODEL_VERSION,
        units: UNITS,
        parameters: validateConfiguration(parameters),
    };
    return JSON.stringify(preset, null, 2) + "\n";
}
