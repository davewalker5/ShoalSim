import assert from "node:assert/strict";
import { test } from "node:test";

import { DEFAULTS } from "../js/configuration.js";
import { EscapeResponse } from "../js/escape-response.js";
import { stepsFor } from "../js/geometry.js";
import { measure } from "../js/measurements.js";
import { Simulation } from "../js/simulation.js";

const CONTROLLED = {
    ...DEFAULTS, population: 2, width: 100, height: 50, noise: 0, time_step: 0.1,
    field_of_view: 360, turn_rate: 3600,
};

/** Compare numerical results within the rounding tolerance of controlled cases. */
function close(actual, expected) {
    assert.ok(Math.abs(actual - expected) < 1e-10, `Expected ${expected}, got ${actual}`);
}

test("fixed settings and a seed reproduce initialisation and noisy steps", () => {
    const config = { ...DEFAULTS, population: 12, predator_enabled: true,
        predator_chase_headings: "Random", social_escape_enabled: true };
    const first = new Simulation(config);
    const second = new Simulation(config);
    const different = new Simulation({ ...config, seed: config.seed + 1 });
    const initial = first.snapshot;
    assert.deepEqual(initial, second.snapshot);
    assert.notDeepEqual(first.snapshot.x, different.snapshot.x);
    for (let step = 0; step < 100; step++) {
        assert.deepEqual(first.advance(), second.advance());
    }

    assert.deepEqual(new Simulation(config).snapshot, initial);
});

test("periodic neighbours repel across the seam from a common starting state", () => {
    const simulation = new Simulation(CONTROLLED, {
        x: [0.05, 99.8], y: [5, 5], headings: [0, 0],
    });
    const initial = simulation.snapshot;
    const frame = simulation.advance();
    close(frame.x[0], 0.25);
    close(frame.x[1], 99.6);
    close(frame.headings[1], -Math.PI);
    assert.deepEqual([...initial.x], [0.05, 99.8]);
});

test("enclosed movement folds multi-wall travel and reflects at exact hits", () => {
    const config = { ...CONTROLLED, population: 1, width: 1, height: 1,
        boundary: "Enclosed", speed: 22.5, time_step: 0.1 };
    const simulation = new Simulation(config, { x: [0.75], y: [0.5], headings: [0] });
    const frame = simulation.advance();
    close(frame.x[0], 1);
    close(frame.headings[0], -Math.PI);
});

test("repulsion ignores the viewing cone and takes priority over alignment", () => {
    const config = { ...CONTROLLED, population: 3, field_of_view: 90 };
    const simulation = new Simulation(config, {
        x: [20, 19.5, 23], y: [20, 20, 20], headings: [0, 0, Math.PI / 2],
    });
    close(simulation.advance().headings[0], 0);
});

test("predator pursues the closest fish or the nearest member of a connected group", () => {
    const config = { ...CONTROLLED, population: 5, predator_enabled: true,
        predator_chase_group_distance: 2, predator_chase_turn_rate: 3600 };
    const initial = {
        x: [51, 44, 42, 40, 38], y: [25, 25, 25, 25, 25], headings: [0, 0, 0, 0, 0],
    };
    const nearest = new Simulation(config, initial).advance();
    const largest = new Simulation({ ...config, predator_mode: "Largest group" },
        initial).advance();
    close(nearest.predator.x, 50.4);
    close(largest.predator.x, 49.6);
    close(nearest.speeds[0], 2.4);
});

test("social copying waits for a persistent visible escape cue", () => {
    const config = { ...CONTROLLED, predator_enabled: true, predator_chase_speed: 0,
        predator_detection_radius: 2, repulsion_radius: 0, orientation_radius: 0,
        attraction_radius: 10, speed: 1, escape_acceleration: 10, turn_rate: 150,
        social_escape_enabled: true, social_reaction_latency: 0.1 };
    const initial = { x: [51, 54], y: [25, 25], headings: [Math.PI / 2, Math.PI / 2] };
    const simulation = new Simulation(config, initial);
    const immediate = new Simulation({ ...config, social_reaction_latency: 0 }, initial);
    simulation.advance();
    immediate.advance();
    close(simulation.advance().speeds[1], 1);
    close(immediate.advance().speeds[1], 2);
    close(simulation.advance().speeds[1], 2);
});

test("escape speed recovery decays the achieved boost and can be interrupted", () => {
    const config = { ...CONTROLLED, escape_recovery_timescale: 0.3 };
    const escape = new EscapeResponse(config);
    close(escape.speed(0, true, 2, 0), 2.4);
    close(escape.speed(0, false, 2.4, 1), 2 + 0.4 * 2 / 3);
    close(escape.speed(0, true, 2.4, 2), 2.8);
    close(escape.speed(0, false, 2.8, 3), 2 + 0.8 * 2 / 3);
    close(escape.speed(0, false, 2.8, 5), 2);
    assert.equal(stepsFor(0.14, 0.01), 14);
});

test("live measurements use periodic geometry and count strict close pairs", () => {
    const config = { ...CONTROLLED, width: 10, height: 10 };
    const simulation = new Simulation(config, {
        x: [9.75, 0.25], y: [5, 5], headings: [-Math.PI / 2, Math.PI / 2],
    });
    const metrics = measure(simulation.snapshot, config);
    close(metrics.polarisation, 0);
    close(metrics.rotationalOrder, 1);
    close(metrics.radiusOfGyration, 0.25);
    close(metrics.meanNearestNeighbourDistance, 0.5);
    close(metrics.meanSpeed, config.speed);
    assert.equal(metrics.closeEncounters, 1);

    simulation.snapshot.x.set([9.5, 0.5]);
    assert.equal(measure(simulation.snapshot, config).closeEncounters, 0);

    simulation.snapshot.x.set([0, 5]);
    const ambiguous = measure(simulation.snapshot, config);
    assert.equal(ambiguous.radiusOfGyration, null);
    assert.equal(ambiguous.rotationalOrder, null);
});

test("a lone fish has no nearest neighbour or usable tangent", () => {
    const config = { ...CONTROLLED, population: 1 };
    const metrics = measure(new Simulation(config).snapshot, config);
    assert.equal(metrics.meanNearestNeighbourDistance, null);
    assert.equal(metrics.rotationalOrder, null);
    assert.equal(metrics.closeEncounters, 0);
    close(metrics.radiusOfGyration, 0);
    close(metrics.polarisation, 1);
});
