/** Snapshot-only measurements for the six live behavioural readouts. */

import { arenaOffset, DIRECTION_TOLERANCE, wrap } from "./geometry.js";

export const MEASUREMENT_INTERVAL = 10;
export const ENCOUNTER_DISTANCE = 1;
const VARIANCE_TOLERANCE = 1e-12;

/** Measure population behaviour from a single coherent simulation step. */
export function measure(snapshot, config) {
    const periodic = config.boundary === "Periodic";
    const directionX = snapshot.headings.map(heading => Math.cos(heading));
    const directionY = snapshot.headings.map(heading => Math.sin(heading));
    const polarisation = Math.min(1, Math.hypot(mean(directionX), mean(directionY)));
    return {
        polarisation,
        ...centreMetrics(snapshot, config, periodic, directionX, directionY),
        ...pairMetrics(snapshot, config, periodic),
        meanSpeed: snapshot.speeds ? mean(snapshot.speeds) : config.speed,
    };
}

/** Measure circulation and spread about the boundary-aware least-squares centre. */
function centreMetrics(snapshot, config, periodic, directionX, directionY) {
    const x = axisCentre(snapshot.x, config.width, periodic);
    const y = axisCentre(snapshot.y, config.height, periodic);
    if (x === null || y === null) {
        return { rotationalOrder: null, radiusOfGyration: null };
    }

    let circulation = 0;
    let squaredRadii = 0;
    let hasTangent = false;
    for (let fish = 0; fish < snapshot.x.length; fish++) {
        const dx = arenaOffset(snapshot.x[fish] - x, config.width, periodic);
        const dy = arenaOffset(snapshot.y[fish] - y, config.height, periodic);
        const squaredRadius = dx * dx + dy * dy;
        const radius = Math.sqrt(squaredRadius);
        squaredRadii += squaredRadius;
        if (radius > DIRECTION_TOLERANCE) {
            hasTangent = true;
            circulation += (dx * directionY[fish] - dy * directionX[fish]) / radius;
        }
    }

    return {
        rotationalOrder: hasTangent
            ? Math.min(1, Math.abs(circulation / snapshot.x.length)) : null,
        radiusOfGyration: Math.sqrt(squaredRadii / snapshot.x.length),
    };
}

/** Find the least-squares centre of one axis, or null for tied periodic minima. */
function axisCentre(coordinates, extent, periodic) {
    if (!periodic) {
        return mean(coordinates);
    }

    // Try each cut of the periodic axis using positions expressed as fractions
    // of its length. The original mean squared position is common to every cut.
    const ordered = coordinates.map(value => wrap(value / extent, 1)).sort();
    const average = mean(ordered);
    const variances = new Float64Array(ordered.length);
    let best = 0;
    let prefix = 0;
    for (let split = 0; split < ordered.length; split++) {
        const centre = average + split / ordered.length;
        variances[split] = (2 * prefix + split) / ordered.length - centre ** 2;
        if (variances[split] < variances[best]) {
            best = split;
        }

        prefix += ordered[split];
    }

    for (let split = 0; split < ordered.length; split++) {
        if (split !== best && variances[split] - variances[best] <= VARIANCE_TOLERANCE) {
            return null;
        }
    }

    return wrap(average + best / ordered.length, 1) * extent;
}

/** Measure mean nearest-neighbour spacing and count each close pair once. */
function pairMetrics(snapshot, config, periodic) {
    const { x, y } = snapshot;
    if (x.length < 2) {
        return { meanNearestNeighbourDistance: null, closeEncounters: 0 };
    }

    const nearest = new Float64Array(x.length).fill(Infinity);
    let closeEncounters = 0;
    for (let fish = 0; fish < x.length; fish++) {
        for (let neighbour = fish + 1; neighbour < x.length; neighbour++) {
            const dx = arenaOffset(x[neighbour] - x[fish], config.width, periodic);
            const dy = arenaOffset(y[neighbour] - y[fish], config.height, periodic);
            const distance = Math.sqrt(dx * dx + dy * dy);
            nearest[fish] = Math.min(nearest[fish], distance);
            nearest[neighbour] = Math.min(nearest[neighbour], distance);
            if (distance < ENCOUNTER_DISTANCE) {
                closeEncounters++;
            }
        }
    }

    return { meanNearestNeighbourDistance: mean(nearest), closeEncounters };
}

/** Average a non-empty array of numeric samples. */
function mean(values) {
    return values.reduce((total, value) => total + value, 0) / values.length;
}
