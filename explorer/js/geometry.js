/** Geometry shared by steering, pursuit and live metrics in Cartesian BL. */

export const FULL_TURN = 2 * Math.PI;
export const RADIANS_PER_DEGREE = Math.PI / 180;
export const DIRECTION_TOLERANCE = 1e-12;

/** Wrap a value onto the half-open interval [0, extent). */
export function wrap(value, extent) {
    const remainder = value % extent;
    const positive = remainder < 0 ? remainder + extent : remainder;
    return positive >= extent ? 0 : positive;
}

/** Wrap a heading or turn to [-π, π) radians. */
export function wrapAngle(angle) {
    return wrap(angle + Math.PI, FULL_TURN) - Math.PI;
}

/** Return the shortest signed offset between two coordinates in the arena. */
export function arenaOffset(offset, extent, periodic) {
    if (periodic && offset > extent / 2) {
        return offset - extent;
    }

    if (periodic && offset < -extent / 2) {
        return offset + extent;
    }

    // At half the arena width, keep the original direction as NumPy does.
    return offset;
}

/** Resolve an axis crossing and return the coordinate and motion component. */
export function moveAxis(coordinate, velocity, extent, periodic) {
    if (periodic) {
        return [wrap(coordinate, extent), velocity];
    }

    // Folding the unbounded path handles any number of wall crossings.
    const folded = wrap(coordinate, 2 * extent);
    const reversed = folded > extent
        || (folded === extent && velocity > 0)
        || (folded === 0 && velocity < 0);
    return [Math.min(folded, 2 * extent - folded), reversed ? -velocity : velocity];
}

/** Convert decimal model settings to a whole-step duration rounded up. */
export function stepsFor(duration, timeStep) {
    // Validated parameters have at most three decimal places. Integer
    // milliseconds prevent binary rounding from adding a step at an exact tie.
    return Math.ceil(Math.round(duration * 1000) / Math.round(timeStep * 1000));
}
