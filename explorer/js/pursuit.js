/** Predator targeting and motion using the fish at the start of each step. */

import { arenaOffset, moveAxis, RADIANS_PER_DEGREE, stepsFor, wrapAngle }
    from "./geometry.js";
import { Random } from "./random.js";

export class Pursuit {
    /** Initialise the predator with a random stream separate from the fish. */
    constructor(config) {
        this.config = config;
        this.periodic = config.boundary === "Periodic";
        this.refreshSteps = stepsFor(config.predator_chase_interval, config.time_step);
        this.target = -1;

        const random = new Random(config.seed ^ 0x80000000);
        const x = config.width * (config.predator_x_percent / 100);
        const y = config.height * (config.predator_y_percent / 100);
        this.initial = {
            x: moveAxis(x, 0, config.width, this.periodic)[0],
            y: moveAxis(y, 0, config.height, this.periodic)[0],
            heading: config.predator_chase_headings === "Random" ? random.heading() : 0,
        };
    }

    /** Advance the predator towards its current detectable target, if any. */
    advance(snapshot) {
        const { config, periodic } = this;
        const predator = snapshot.predator;
        if (snapshot.step % this.refreshSteps === 0) {
            this.target = this.selectTarget(snapshot);
        }

        let heading = predator.heading;
        if (this.target >= 0) {
            const dx = arenaOffset(snapshot.x[this.target] - predator.x,
                config.width, periodic);
            const dy = arenaOffset(snapshot.y[this.target] - predator.y,
                config.height, periodic);
            const distance = Math.sqrt(dx * dx + dy * dy);
            if (distance > config.predator_chase_radius) {
                this.target = -1;
            } else if (distance > 0) {
                const turn = wrapAngle(Math.atan2(dy, dx) - heading);
                const limit = config.predator_chase_turn_rate
                    * RADIANS_PER_DEGREE * config.time_step;
                heading += Math.max(-limit, Math.min(limit, turn));
            }
        }

        const speed = config.predator_chase_speed;
        const vx = speed * Math.cos(heading);
        const vy = speed * Math.sin(heading);
        const [x, boundedVX] = moveAxis(predator.x + vx * config.time_step,
            vx, config.width, periodic);
        const [y, boundedVY] = moveAxis(predator.y + vy * config.time_step,
            vy, config.height, periodic);
        if (speed > 0) {
            heading = Math.atan2(boundedVY, boundedVX);
        }

        return { x, y, heading: wrapAngle(heading) };
    }

    /** Select the closest visible fish or the nearest member of the largest group. */
    selectTarget(snapshot) {
        const { config, periodic } = this;
        const visible = [];
        const distances = new Float64Array(config.population);
        let nearest = -1;
        for (let fish = 0; fish < config.population; fish++) {
            const dx = arenaOffset(snapshot.x[fish] - snapshot.predator.x,
                config.width, periodic);
            const dy = arenaOffset(snapshot.y[fish] - snapshot.predator.y,
                config.height, periodic);
            const distance = Math.sqrt(dx * dx + dy * dy);
            if (distance > config.predator_chase_radius) {
                continue;
            }

            distances[fish] = distance;
            visible.push(fish);
            if (nearest < 0 || distance < distances[nearest]) {
                nearest = fish;
            }
        }

        if (config.predator_mode === "Nearest group" || nearest < 0) {
            return nearest;
        }

        return this.largestGroupTarget(snapshot, visible, distances);
    }

    /** Find connected groups among detectable fish and resolve group-size ties. */
    largestGroupTarget(snapshot, visible, distances) {
        const { config, periodic } = this;
        const assigned = new Uint8Array(config.population);
        const linkDistance = config.predator_chase_group_distance;
        let target = -1;
        let largest = 0;
        for (const first of visible) {
            if (assigned[first]) {
                continue;
            }

            const members = [first];
            assigned[first] = 1;
            let nearest = first;

            // A chain of visible neighbours can connect fish farther apart than
            // the link distance. Visit each newly discovered member in turn.
            for (const fish of members) {
                if (isCloser(fish, nearest, distances)) {
                    nearest = fish;
                }

                for (const neighbour of visible) {
                    if (assigned[neighbour]) {
                        continue;
                    }

                    const dx = arenaOffset(snapshot.x[neighbour] - snapshot.x[fish],
                        config.width, periodic);
                    const dy = arenaOffset(snapshot.y[neighbour] - snapshot.y[fish],
                        config.height, periodic);
                    if (Math.sqrt(dx * dx + dy * dy) <= linkDistance) {
                        assigned[neighbour] = 1;
                        members.push(neighbour);
                    }
                }
            }

            if (members.length > largest
                || (members.length === largest && isCloser(nearest, target, distances))) {
                largest = members.length;
                target = nearest;
            }
        }

        return target;
    }
}

/** Prefer the closer fish, breaking ties by stable population index. */
function isCloser(candidate, incumbent, distances) {
    return distances[candidate] < distances[incumbent]
        || (distances[candidate] === distances[incumbent] && candidate < incumbent);
}
