/** Run physics and sample the monitor away from the page's UI thread. */

import { measure, MEASUREMENT_INTERVAL } from "./measurements.js";
import { Simulation } from "./simulation.js";

const MAX_STEPS_PER_TICK = 8;
const TICK_BUDGET_MS = 12;
const MILLISECONDS_PER_SECOND = 1000;

class Playback {
    /** Wait for validated settings before accepting playback commands. */
    constructor() {
        this.simulation = null;
        this.revision = 0;
        this.measurements = null;
        this.running = false;
        this.lastTick = 0;
        this.credit = 0;
    }

    /** Apply one command, preserving the order in which the page sent it. */
    receive({ type, config, revision }) {
        switch (type) {
            case "reset":
                this.simulation = new Simulation(config);
                this.revision = revision;
                this.running = false;
                this.credit = 0;
                this.measurements = null;
                this.publish(type);
                break;
            case "play":
                this.running = true;
                this.lastTick = performance.now();
                this.publish(type);
                break;
            case "pause":
                this.running = false;
                this.credit = 0;
                this.publish(type);
                break;
            case "tick":
                this.tick();
                break;
        }
    }

    /** Advance due steps, dropping backlog while keeping the physics step fixed. */
    tick() {
        if (!this.running) {
            this.publish("tick", false);
            return;
        }

        const now = performance.now();
        const { config } = this.simulation;
        const timeStep = config.time_step;
        const elapsed = (now - this.lastTick) / MILLISECONDS_PER_SECOND;
        this.credit = Math.min(this.credit + elapsed, timeStep * MAX_STEPS_PER_TICK);
        this.lastTick = now;
        let advanced = false;
        while (this.credit >= timeStep) {
            const snapshot = this.simulation.advance();
            advanced = true;
            this.credit -= timeStep;
            if (snapshot.step % MEASUREMENT_INTERVAL === 0) {
                this.measurements = measure(snapshot, config);
            }

            if (performance.now() - now >= TICK_BUDGET_MS) {
                this.credit %= timeStep;
                break;
            }
        }

        this.publish("tick", advanced);
    }

    /** Reply to the page with the latest drawable state when it has changed. */
    publish(type, includeSnapshot = true) {
        let frame = null;
        if (includeSnapshot) {
            const { x, y, headings, predator, step } = this.simulation.snapshot;
            frame = { x, y, headings, predator, step, measurements: this.measurements };
        }

        // Structured cloning leaves the model's arrays available for the next step.
        self.postMessage({ type, revision: this.revision, frame });
    }
}

const playback = new Playback();
self.addEventListener("message", ({ data }) => playback.receive(data));
