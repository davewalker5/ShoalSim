/** Deterministic random samples for initial positions, headings and turn noise. */

import { FULL_TURN } from "./geometry.js";

const UINT32_RANGE = 2 ** 32;

export class Random {
    /** Initialise the 32-bit Mulberry32 stream with the supplied seed. */
    constructor(seed) {
        this.state = seed >>> 0;
    }

    /** Draw a uniform sample in [0, 1). */
    uniform() {
        this.state = (this.state + 0x6D2B79F5) >>> 0;
        let mixed = this.state;
        mixed = Math.imul(mixed ^ (mixed >>> 15), mixed | 1);
        mixed ^= mixed + Math.imul(mixed ^ (mixed >>> 7), mixed | 61);
        return ((mixed ^ (mixed >>> 14)) >>> 0) / UINT32_RANGE;
    }

    /** Draw a standard normal sample using the Box–Muller transform. */
    normal() {
        return Math.sqrt(-2 * Math.log(1 - this.uniform()))
            * Math.cos(FULL_TURN * this.uniform());
    }

    /** Draw a heading in [-π, π) radians. */
    heading() {
        return FULL_TURN * this.uniform() - Math.PI;
    }
}
