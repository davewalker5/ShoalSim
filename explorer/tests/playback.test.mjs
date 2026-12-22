import assert from "node:assert/strict";
import { test } from "node:test";

import { DEFAULTS } from "../js/configuration.js";

test("worker handles play, live sampling, pause and deterministic reset", async context => {
    let listener;
    let reply;
    let time = 0;
    const previousPerformance = globalThis.performance;
    globalThis.performance = { now: () => time };
    globalThis.self = {
        addEventListener(type, callback) {
            assert.equal(type, "message");
            listener = callback;
        },
        postMessage(message) {
            reply = structuredClone(message);
        },
    };
    context.after(() => {
        delete globalThis.self;
        globalThis.performance = previousPerformance;
    });

    await import("../js/simulation-worker.js");

    const config = { ...DEFAULTS, population: 4, time_step: 0.125 };
    listener({ data: { type: "reset", config, revision: 1 } });
    assert.equal(reply.revision, 1);
    assert.equal(reply.frame.step, 0);
    assert.equal(reply.frame.measurements, null);
    const initial = reply.frame;
    listener({ data: { type: "tick" } });
    assert.equal(reply.frame, null);

    listener({ data: { type: "play" } });
    for (let step = 1; step <= 10; step++) {
        time += 125;
        listener({ data: { type: "tick" } });
        assert.equal(reply.frame.step, step);
        if (step < 10) {
            assert.equal(reply.frame.measurements, null);
        }
    }

    assert.ok(reply.frame.measurements.polarisation >= 0);
    assert.equal(reply.frame.measurements.meanSpeed, config.speed);

    listener({ data: { type: "pause" } });
    assert.equal(reply.frame.step, 10);
    time += 1000;
    listener({ data: { type: "tick" } });
    assert.equal(reply.frame, null);

    listener({ data: { type: "reset", config, revision: 2 } });
    assert.equal(reply.revision, 2);
    assert.deepEqual(reply.frame, initial);
});
