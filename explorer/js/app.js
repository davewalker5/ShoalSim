/** Coordinate user actions, the simulation worker and the live display. */

import { ArenaView } from "./arena-view.js";
import { DEFAULTS, readPreset, validateConfiguration, writePreset } from "./configuration.js";
import { ENCOUNTER_DISTANCE } from "./measurements.js";
import { ParameterEditor } from "./parameter-editor.js";

const METRICS = [
    ["polarisation", "Polarisation", 3, "", "Agreement of headings from 0 to 1."],
    ["rotationalOrder", "Rotational order", 3, "", "Coherent circulation from 0 to 1."],
    ["meanNearestNeighbourDistance", "Mean nearest-neighbour distance", 2, "BL",
        "Mean distance to each fish’s closest neighbour."],
    ["radiusOfGyration", "Radius of gyration", 2, "BL",
        "Root mean square distance from the population centre."],
    ["meanSpeed", "Mean speed", 2, "BL/s", "Mean speed including any escape boosts."],
    ["closeEncounters", "Close encounters", 0, "pairs",
        `Distinct fish pairs strictly closer than ${ENCOUNTER_DISTANCE} BL.`],
];

class Explorer {
    /** Wire up an initially paused explorer and initialise its worker. */
    constructor() {
        this.form = document.querySelector("#parameters");
        this.editor = new ParameterEditor(this.form);
        this.view = new ArenaView(document.querySelector("#arena"));
        this.metrics = buildMetrics(document.querySelector("#metrics"));
        this.runInfo = document.querySelector("#run-info");
        this.error = document.querySelector("#settings-error");
        this.play = document.querySelector("#play");
        this.reset = document.querySelector("#reset");
        this.loadPreset = document.querySelector("#load-preset");
        this.savePreset = document.querySelector("#save-preset");
        this.defaults = document.querySelector("#defaults");
        this.file = document.querySelector("#preset-file");
        this.config = DEFAULTS;
        this.revision = 0;
        this.running = false;
        this.pending = "reset";
        this.invalid = false;
        this.failed = false;
        this.animation = null;

        this.bindControls();
        this.updateControls();
        try {
            this.worker = new Worker(new URL("./simulation-worker.js", import.meta.url),
                { type: "module" });
            this.worker.addEventListener("message", ({ data }) => this.receive(data));
            this.worker.addEventListener("error", event => this.fail(event.message));
            this.worker.addEventListener("messageerror", () => this.fail(""));
            this.apply(DEFAULTS, true);
        } catch (error) {
            this.fail(error.message);
        }
    }

    /** Attach the editor, transport and preset interactions. */
    bindControls() {
        this.form.addEventListener("change", () => this.commitEditor());
        this.form.addEventListener("submit", event => event.preventDefault());
        this.editor.newSeed.addEventListener("click", () => {
            this.editor.randomiseSeed();
            this.commitEditor();
        });
        this.play.addEventListener("click", () => this.togglePlayback());
        this.reset.addEventListener("click", () => this.apply(this.config));
        this.defaults.addEventListener("click", () => this.apply(DEFAULTS));
        this.loadPreset.addEventListener("click", () => this.file.click());
        this.file.addEventListener("change", () => this.importPreset());
        this.savePreset.addEventListener("click", () => downloadPreset(this.config));
    }

    /** Apply a valid editor change while preserving the active run on invalid input. */
    commitEditor() {
        let settings;
        try {
            settings = validateConfiguration(this.editor.values());
        } catch (error) {
            this.invalid = true;
            this.showError(error.message);
            this.updateControls();
            return;
        }

        this.invalid = false;
        this.showError("");
        if (Object.keys(settings).some(name => settings[name] !== this.config[name])) {
            this.apply(settings);
        } else {
            this.updateControls();
        }
    }

    /** Start a fresh paused run using settings already validated by the page. */
    apply(settings, wait = false) {
        this.stopAnimation();
        this.config = settings;
        this.editor.load(settings);
        this.running = false;
        this.pending = wait ? "reset" : null;
        this.invalid = false;
        this.revision++;
        this.showError("");
        this.updateControls();
        this.worker.postMessage({ type: "reset", config: settings, revision: this.revision });
    }

    /** Validate an uploaded preset before replacing the active settings. */
    async importPreset() {
        const file = this.file.files[0];
        this.file.value = "";
        if (!file || this.pending || this.running || this.failed) {
            return;
        }

        this.pending = "import";
        this.updateControls();
        try {
            const settings = readPreset(await file.text());
            if (!this.failed) {
                this.apply(settings);
            }
        } catch (error) {
            this.pending = null;
            this.showError(`Could not load preset. ${error.message}`);
            this.updateControls();
        }
    }

    /** Play or pause, waiting for the worker to acknowledge the transition. */
    togglePlayback() {
        this.pending = this.running ? "pause" : "play";
        this.stopAnimation();
        this.updateControls();
        this.worker.postMessage({ type: this.pending });
    }

    /** Display a worker reply and request another tick only after it arrives. */
    receive({ type, revision, frame }) {
        if (revision !== this.revision || this.failed) {
            return;
        }

        if (frame) {
            this.display(frame);
        }

        if (type === this.pending) {
            this.running = type === "play";
            this.pending = null;
            this.updateControls();
        }

        if (this.running && !this.pending) {
            this.animation = requestAnimationFrame(() => {
                this.animation = null;
                this.worker.postMessage({ type: "tick" });
            });
        }
    }

    /** Cancel any animation callback that has yet to request a worker tick. */
    stopAnimation() {
        if (this.animation !== null) {
            cancelAnimationFrame(this.animation);
            this.animation = null;
        }
    }

    /** Update the arena, run time and the latest scheduled metric sample. */
    display(frame) {
        this.view.display(this.config, frame);
        const time = (frame.step * this.config.time_step).toFixed(2);
        this.runInfo.textContent =
            `${this.config.population} fish · ${time} s · Step ${frame.step}`;
        for (const [name, , decimals, unit] of METRICS) {
            const value = frame.measurements?.[name];
            this.metrics.get(name).textContent = value == null
                ? "—" : `${value.toFixed(decimals)}${unit ? ` ${unit}` : ""}`;
        }
    }

    /** Keep the available actions consistent with the active run and editor. */
    updateControls() {
        const idle = !this.failed && !this.pending;
        const editable = idle && !this.running;
        this.editor.setEnabled(editable);
        this.play.textContent = this.running ? "Pause" : "Play";
        this.play.disabled = !idle || this.invalid;
        this.reset.disabled = !idle;
        this.loadPreset.disabled = !editable;
        this.defaults.disabled = !editable;
        this.savePreset.disabled = !editable || this.invalid;
    }

    /** Show validation or startup feedback close to the settings. */
    showError(message) {
        this.error.textContent = message;
        this.error.hidden = !message;
    }

    /** Stop the controls safely when the simulation worker cannot continue. */
    fail(detail) {
        this.failed = true;
        this.stopAnimation();
        this.worker?.terminate();
        this.updateControls();
        this.runInfo.textContent = "Simulation unavailable";
        this.showError(detail ? `The simulation worker stopped. ${detail}`
            : "The simulation worker could not run. Open the explorer over HTTP or HTTPS.");
    }
}

/** Construct the six population measurement cards in their desktop order. */
function buildMetrics(container) {
    const readings = new Map();
    for (const [name, title, , , description] of METRICS) {
        const card = document.createElement("div");
        card.title = description;
        const label = document.createElement("dt");
        label.textContent = title;
        const value = document.createElement("dd");
        value.textContent = "—";
        card.append(label, value);
        container.append(card);
        readings.set(name, value);
    }

    return readings;
}

/** Download only the active, validated simulation parameters as JSON. */
function downloadPreset(config) {
    const blob = new Blob([writePreset(config)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "shoalsim-preset.json";
    document.body.append(link);
    link.click();
    link.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

new Explorer();
