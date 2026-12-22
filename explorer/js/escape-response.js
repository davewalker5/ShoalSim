/** State for social reaction latency and escape speed recovery. */

import { stepsFor } from "./geometry.js";

export class EscapeResponse {
    /** Prepare per-fish state for the configured escape and recovery rules. */
    constructor(config) {
        this.normalSpeed = config.speed;
        this.acceleration = config.escape_acceleration * config.time_step;
        this.maximumSpeed = config.speed * config.escape_speed_multiplier;
        this.recoveryDuration = config.escape_recovery_timescale / config.time_step;
        this.recoverySteps = stepsFor(config.escape_recovery_timescale, config.time_step);
        this.delaySteps = stepsFor(config.social_reaction_latency, config.time_step);
        this.targets = new Int32Array(config.population).fill(-1);
        this.selectedSince = new Float64Array(config.population);
        this.lastResponse = new Float64Array(config.population);
        this.lastEscapeSpeed = new Float64Array(config.population).fill(config.speed);
    }

    /** Return whether a continuously selected cue has persisted long enough. */
    ready(fish, target, step) {
        if (target !== this.targets[fish]) {
            this.targets[fish] = target;
            this.selectedSince[fish] = step;
        }

        return target >= 0 && step - this.selectedSince[fish] >= this.delaySteps;
    }

    /** Update speed from a direct or social cue, or decay the previous boost. */
    speed(fish, responding, current, step) {
        if (responding) {
            const accelerated = Math.min(current + this.acceleration, this.maximumSpeed);
            this.lastResponse[fish] = step;
            this.lastEscapeSpeed[fish] = accelerated;
            return accelerated;
        }

        const elapsed = step - this.lastResponse[fish];
        if (elapsed >= this.recoverySteps) {
            return this.normalSpeed;
        }

        // Recover from the speed actually reached on the last responding step.
        const remaining = Math.max(0, 1 - elapsed / this.recoveryDuration);
        return this.normalSpeed
            + (this.lastEscapeSpeed[fish] - this.normalSpeed) * remaining;
    }
}
