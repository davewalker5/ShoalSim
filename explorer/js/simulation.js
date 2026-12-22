/** Fixed-step synchronous three-zone schooling in Cartesian body lengths. */

import { validateConfiguration } from "./configuration.js";
import { EscapeResponse } from "./escape-response.js";
import {
    arenaOffset, DIRECTION_TOLERANCE, moveAxis, RADIANS_PER_DEGREE, wrap, wrapAngle,
} from "./geometry.js";
import { Pursuit } from "./pursuit.js";
import { Random } from "./random.js";

/**
 * Simulation poses use Cartesian body lengths and radians anticlockwise from +X.
 *
 * @typedef {object} Snapshot
 * @property {Float64Array} x
 * @property {Float64Array} y
 * @property {Float64Array} headings
 * @property {Float64Array|null} speeds Per-fish speeds in BL/s when boosts are enabled.
 * @property {{x: number, y: number, heading: number}|null} predator
 * @property {number} step Number of completed fixed time steps.
 */

export class Simulation {
    /** Initialise a seeded run or start from supplied x, y and heading arrays. */
    constructor(parameters, initial = null) {
        const config = validateConfiguration(parameters);
        this.config = config;
        this.periodic = config.boundary === "Periodic";
        this.random = new Random(config.seed);
        this.pursuit = config.predator_enabled ? new Pursuit(config) : null;
        this.escape = this.pursuit && config.escape_speed_multiplier > 1
            && config.speed > 0 ? new EscapeResponse(config) : null;
        this.social = Boolean(this.escape && config.social_escape_enabled
            && config.social_response_strength > 0);
        this.turnRates = null;
        this.viewThreshold = Math.cos(config.field_of_view * RADIANS_PER_DEGREE / 2)
            - DIRECTION_TOLERANCE;
        this.noise = config.noise * RADIANS_PER_DEGREE * Math.sqrt(config.time_step);
        this.turnLimit = config.turn_rate * RADIANS_PER_DEGREE * config.time_step;
        this.snapshot = this.initialSnapshot(initial);
    }

    /** Construct the time-zero snapshot with normal swimming speed. */
    initialSnapshot(initial) {
        const { config, random } = this;
        if (initial) {
            validateInitial(initial, config);
        }

        const x = new Float64Array(config.population);
        const y = new Float64Array(config.population);
        const headings = new Float64Array(config.population);
        for (let fish = 0; fish < config.population; fish++) {
            const initialX = initial ? initial.x[fish] : random.uniform() * config.width;
            const initialY = initial ? initial.y[fish] : random.uniform() * config.height;
            x[fish] = this.periodic ? wrap(initialX, config.width) : initialX;
            y[fish] = this.periodic ? wrap(initialY, config.height) : initialY;
        }

        for (let fish = 0; fish < config.population; fish++) {
            if (initial) {
                headings[fish] = wrapAngle(initial.headings[fish]);
            } else if (config.headings === "Random") {
                headings[fish] = random.heading();
            }
        }

        return {
            x, y, headings, step: 0,
            predator: this.pursuit?.initial ?? null,
            speeds: this.escape ? new Float64Array(config.population).fill(config.speed) : null,
        };
    }

    /**
     * Advance all fish and the predator using the same start-of-step snapshot.
     *
     * @returns {Snapshot} New state with the previous arrays left untouched.
     */
    advance() {
        const { snapshot, config } = this;
        const directions = {
            x: snapshot.headings.map(heading => Math.cos(heading)),
            y: snapshot.headings.map(heading => Math.sin(heading)),
        };
        const cues = this.socialCues();
        const x = new Float64Array(config.population);
        const y = new Float64Array(config.population);
        const headings = new Float64Array(config.population);
        const speeds = this.escape ? new Float64Array(config.population) : null;
        const turnRates = this.social ? new Float64Array(config.population) : null;
        for (let fish = 0; fish < config.population; fish++) {
            const threat = this.directThreat(fish, directions);
            const steering = this.neighbourSteering(fish, directions,
                threat.detected ? null : cues);
            const copying = this.social && this.escape.ready(fish, steering.target,
                snapshot.step);
            let desiredX = steering.x + threat.x;
            let desiredY = steering.y + threat.y;
            if (copying) {
                desiredX += config.social_response_strength * directions.x[steering.target];
                desiredY += config.social_response_strength * directions.y[steering.target];
            }

            const heading = this.steer(snapshot.headings[fish], desiredX, desiredY);
            let speed = config.speed;
            if (this.escape) {
                speed = this.escape.speed(fish, threat.detected || copying,
                    snapshot.speeds[fish], snapshot.step);
                speeds[fish] = speed;
            }

            [x[fish], y[fish], headings[fish]] = this.moveFish(fish, heading, speed);
            if (turnRates) {
                turnRates[fish] = Math.abs(wrapAngle(headings[fish] - snapshot.headings[fish]))
                    / (RADIANS_PER_DEGREE * config.time_step);
            }
        }

        const predator = this.pursuit?.advance(snapshot) ?? null;
        this.turnRates = turnRates;
        this.snapshot = { x, y, headings, speeds, predator, step: snapshot.step + 1 };
        return this.snapshot;
    }

    /** Identify observable escape movements from the last completed step. */
    socialCues() {
        if (!this.turnRates) {
            return null;
        }

        const { config } = this;
        const threshold = config.speed * config.social_speed_threshold;
        return this.snapshot.speeds.map((speed, fish) => Number(speed > config.speed
            && speed >= threshold && this.turnRates[fish] >= config.social_turn_threshold));
    }

    /** Calculate omnidirectional detection and weighted steering away from danger. */
    directThreat(fish, directions) {
        const { config, periodic, snapshot } = this;
        if (snapshot.predator === null) {
            return { detected: false, x: 0, y: 0 };
        }

        const dx = arenaOffset(snapshot.x[fish] - snapshot.predator.x,
            config.width, periodic);
        const dy = arenaOffset(snapshot.y[fish] - snapshot.predator.y,
            config.height, periodic);
        const distance = Math.sqrt(dx * dx + dy * dy);
        if (distance >= config.predator_detection_radius) {
            return { detected: false, x: 0, y: 0 };
        }

        const proximity = 1 - distance / config.predator_detection_radius;
        const weight = config.predator_avoidance_weight
            * proximity ** config.predator_avoidance_exponent;
        return {
            detected: true,
            x: weight * (distance > 0 ? dx / distance : directions.x[fish]),
            y: weight * (distance > 0 ? dy / distance : directions.y[fish]),
        };
    }

    /** Accumulate three-zone preferences and select the nearest visible social cue. */
    neighbourSteering(fish, directions, cues) {
        const { config, periodic, snapshot } = this;
        const originX = snapshot.x[fish];
        const originY = snapshot.y[fish];
        let repulsionX = 0;
        let repulsionY = 0;
        let orientationX = 0;
        let orientationY = 0;
        let attractionX = 0;
        let attractionY = 0;
        let repelling = false;
        let target = -1;
        let targetDistance = Infinity;
        for (let neighbour = 0; neighbour < config.population; neighbour++) {
            if (neighbour === fish) {
                continue;
            }

            const dx = arenaOffset(snapshot.x[neighbour] - originX, config.width, periodic);
            const dy = arenaOffset(snapshot.y[neighbour] - originY, config.height, periodic);
            const distance = Math.sqrt(dx * dx + dy * dy);
            if (distance > config.attraction_radius) {
                continue;
            }

            const bearingX = distance > DIRECTION_TOLERANCE ? dx / distance : 0;
            const bearingY = distance > DIRECTION_TOLERANCE ? dy / distance : 0;
            const alignment = bearingX * directions.x[fish] + bearingY * directions.y[fish];
            const visible = config.field_of_view === 360 || alignment >= this.viewThreshold;
            if (visible && cues?.[neighbour] && distance < targetDistance) {
                target = neighbour;
                targetDistance = distance;
            }

            // Repulsion sees all directions. Even cancelling repulsion takes
            // priority over the other zones when any neighbour is in range.
            if (distance <= config.repulsion_radius && config.repulsion_radius > 0) {
                repelling = true;
                repulsionX -= bearingX;
                repulsionY -= bearingY;
            } else if (visible && distance > config.repulsion_radius
                && distance <= config.orientation_radius) {
                orientationX += directions.x[neighbour];
                orientationY += directions.y[neighbour];
            } else if (visible && distance > config.orientation_radius) {
                attractionX += bearingX;
                attractionY += bearingY;
            }
        }

        if (repelling) {
            return { x: repulsionX, y: repulsionY, target };
        }

        // Normalise the two zones separately so both have equal steering weight.
        const orientation = unitVector(orientationX, orientationY);
        const attraction = unitVector(attractionX, attractionY);
        return { x: orientation[0] + attraction[0], y: orientation[1] + attraction[1], target };
    }

    /** Add Gaussian turn noise before enforcing the angular speed limit. */
    steer(heading, desiredX, desiredY) {
        const desired = Math.sqrt(desiredX * desiredX + desiredY * desiredY)
            > DIRECTION_TOLERANCE ? Math.atan2(desiredY, desiredX) : heading;
        const turn = wrapAngle(desired - heading + this.noise * this.random.normal());
        return heading + Math.max(-this.turnLimit, Math.min(this.turnLimit, turn));
    }

    /** Swim along the new heading and apply the configured arena boundaries. */
    moveFish(fish, heading, speed) {
        const { config, periodic, snapshot } = this;
        const dx = Math.cos(heading);
        const dy = Math.sin(heading);
        const travel = speed * config.time_step;
        const [x, boundedDX] = moveAxis(snapshot.x[fish] + dx * travel,
            dx, config.width, periodic);
        const [y, boundedDY] = moveAxis(snapshot.y[fish] + dy * travel,
            dy, config.height, periodic);
        if (!periodic && speed > 0) {
            heading = Math.atan2(boundedDY, boundedDX);
        }

        return [x, y, wrapAngle(heading)];
    }
}

/** Normalise a Cartesian vector, preserving a negligible or zero direction. */
function unitVector(x, y) {
    const length = Math.sqrt(x * x + y * y);
    return length > DIRECTION_TOLERANCE ? [x / length, y / length] : [0, 0];
}

/** Reject initial coordinates or headings outside the model's supported domain. */
function validateInitial(initial, config) {
    for (const [values, extent] of [
        [initial.x, config.width], [initial.y, config.height], [initial.headings, null],
    ]) {
        if (values?.length !== config.population) {
            throw new Error("Supply one position and heading per fish.");
        }

        for (const value of values) {
            if (!Number.isFinite(value) || (extent !== null && (value < 0 || value > extent))) {
                throw new Error("Initial headings must be finite and positions inside the arena.");
            }
        }
    }
}
