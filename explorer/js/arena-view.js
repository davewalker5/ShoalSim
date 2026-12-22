/** Draw the simulation arena using its Cartesian scale and agent headings. */

const ARENA_MARGIN = 16;
const SCALE_GUTTER = 24;
const FISH_COLOUR = "#7cc4ff";
const PREDATOR_COLOUR = "#fb7185";

export class ArenaView {
    /** Prepare the high-DPI canvas and observe changes to its display size. */
    constructor(canvas) {
        this.canvas = canvas;
        this.context = canvas.getContext("2d");
        this.config = null;
        this.frame = null;
        this.glyph = fishGlyph();
        this.resizeObserver = new ResizeObserver(() => this.draw());
        this.resizeObserver.observe(canvas);
    }

    /** Display a new frame, using the model settings that produced it. */
    display(config, frame) {
        this.config = config;
        this.frame = frame;
        this.draw();
    }

    /** Fit the arena without distorting body lengths or inverting headings. */
    draw() {
        if (!this.frame) {
            return;
        }

        const { canvas, context, config } = this;
        const { width, height } = canvas.getBoundingClientRect();
        const availableWidth = width - 2 * ARENA_MARGIN;
        const availableHeight = height - ARENA_MARGIN - SCALE_GUTTER;
        if (availableWidth <= 0 || availableHeight <= 0) {
            return;
        }

        const pixelRatio = window.devicePixelRatio || 1;
        const bufferWidth = Math.round(width * pixelRatio);
        const bufferHeight = Math.round(height * pixelRatio);
        if (canvas.width !== bufferWidth || canvas.height !== bufferHeight) {
            canvas.width = bufferWidth;
            canvas.height = bufferHeight;
        }

        context.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
        context.clearRect(0, 0, width, height);
        const scale = Math.min(availableWidth / config.width, availableHeight / config.height);
        const arenaWidth = config.width * scale;
        const arenaHeight = config.height * scale;
        const left = (width - arenaWidth) / 2;
        const top = ARENA_MARGIN + (availableHeight - arenaHeight) / 2;
        const arena = { left, top, width: arenaWidth, height: arenaHeight, scale };

        context.fillStyle = "#111827";
        context.fillRect(left, top, arenaWidth, arenaHeight);
        this.drawAgents(arena);
        context.strokeStyle = "#455774";
        context.strokeRect(left, top, arenaWidth, arenaHeight);
        this.drawScale(arena);
    }

    /** Draw the fish and predator inside the arena, with the model's positive Y up. */
    drawAgents(arena) {
        const { context, frame } = this;
        const size = Math.max(2.5, Math.min(8, arena.scale));
        context.save();
        context.beginPath();
        context.rect(arena.left, arena.top, arena.width, arena.height);
        context.clip();

        context.fillStyle = FISH_COLOUR;
        for (let fish = 0; fish < frame.x.length; fish++) {
            this.drawFish(arena, frame.x[fish], frame.y[fish], frame.headings[fish], size);
        }

        if (frame.predator) {
            const { x, y, heading } = frame.predator;
            context.fillStyle = PREDATOR_COLOUR;
            this.drawFish(arena, x, y, heading, size * 1.75);
        }

        context.restore();
    }

    /** Position and rotate the reusable fish silhouette. */
    drawFish(arena, x, y, heading, size) {
        const { context } = this;
        context.save();
        context.translate(arena.left + x * arena.scale,
            arena.top + arena.height - y * arena.scale);
        context.rotate(-heading);
        context.scale(size, size);
        context.fill(this.glyph, "evenodd");
        context.restore();
    }

    /** Draw a body-length scale below the arena. */
    drawScale(arena) {
        const { context } = this;
        const length = Math.min(10, this.config.width / 4);
        const start = Math.max(arena.left, ARENA_MARGIN);
        const end = start + length * arena.scale;
        const baseline = arena.top + arena.height + 13;
        context.strokeStyle = "#9ca3af";
        context.fillStyle = "#cbd5e1";
        context.beginPath();
        context.moveTo(start, baseline);
        context.lineTo(end, baseline);
        context.stroke();
        context.font = "12px system-ui";
        context.textBaseline = "middle";
        context.fillText(`${length.toLocaleString("en-GB", {
            maximumFractionDigits: 5,
        })} BL`, end + 6, baseline);
    }
}

/** Build a right-facing, unit-scale version of the desktop fish silhouette. */
function fishGlyph() {
    const path = new Path2D();
    path.moveTo(1, 0);
    path.bezierCurveTo(0.65, -0.62, -0.07, -0.57, -0.52, -0.14);
    path.lineTo(-1, -0.48);
    path.lineTo(-0.84, 0);
    path.lineTo(-1, 0.48);
    path.lineTo(-0.52, 0.14);
    path.bezierCurveTo(-0.07, 0.57, 0.65, 0.62, 1, 0);
    path.closePath();
    path.moveTo(0.65, -0.12);
    path.arc(0.54, -0.12, 0.11, 0, 2 * Math.PI);
    return path;
}
