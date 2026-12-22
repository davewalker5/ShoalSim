import assert from "node:assert/strict";
import { test } from "node:test";

import {
    DEFAULTS, readPreset, validateConfiguration, writePreset,
} from "../js/configuration.js";

test("desktop recording options are ignored on import and omitted on export", () => {
    const desktop = JSON.parse(writePreset(DEFAULTS));
    desktop.recording = { enabled: true, interval: 10 };
    assert.deepEqual(readPreset(JSON.stringify(desktop)), DEFAULTS);
    const config = { ...DEFAULTS, predator_enabled: true, seed: 2147483647 };
    const exported = writePreset(config);
    assert.deepEqual(readPreset(exported), config);
    assert.equal(Object.hasOwn(JSON.parse(exported), "recording"), false);
});

test("old predator presets preserve constant swimming speed", () => {
    const preset = JSON.parse(writePreset({ ...DEFAULTS, predator_enabled: true }));
    for (const field of Object.keys(preset.parameters)) {
        if (field.startsWith("social_") || field.startsWith("escape_")) {
            delete preset.parameters[field];
        }
    }

    const settings = readPreset(JSON.stringify(preset));
    assert.equal(settings.predator_enabled, true);
    assert.equal(settings.escape_speed_multiplier, 1);
    assert.equal(settings.social_escape_enabled, false);
});

test("malformed presets and physically invalid settings are rejected", () => {
    assert.throws(() => readPreset("{"), /valid JSON/);
    assert.throws(() => readPreset("null"), /version or units/);
    assert.throws(() => validateConfiguration({ ...DEFAULTS, width: 0 }), /Width/);
    assert.throws(() => validateConfiguration({ ...DEFAULTS, seed: 1.5 }), /Seed/);
    assert.throws(() => validateConfiguration({ ...DEFAULTS, repulsion_radius: 6 }),
        /Zone radii/);
    const preset = JSON.parse(writePreset(DEFAULTS));
    delete preset.parameters.width;
    assert.throws(() => readPreset(JSON.stringify(preset)), /recognised set/);
});
