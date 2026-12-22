/** Build and read the browser's grouped simulation parameter controls. */

import { DEFAULTS } from "./configuration.js";
import { PARAMETER_GROUPS } from "./parameters.js";

export class ParameterEditor {
    /** Add labelled controls for all model inputs to the settings form. */
    constructor(form) {
        this.form = form;
        this.controls = new Map();
        this.newSeed = document.createElement("button");
        this.newSeed.type = "button";
        this.newSeed.textContent = "New seed";
        this.newSeed.title = "Choose a different random seed";
        for (const group of PARAMETER_GROUPS) {
            this.addGroup(group);
        }

        this.load(DEFAULTS);
    }

    /** Add one collapsible settings group to the form. */
    addGroup({ title, fields }) {
        const section = document.createElement("details");
        section.className = "control-section";
        section.open = title === "Population" || title === "Behavioural zones";
        const summary = document.createElement("summary");
        summary.textContent = title;
        const grid = document.createElement("div");
        grid.className = "parameter-grid";
        for (const [name, field] of Object.entries(fields)) {
            const control = buildControl(name, field);
            this.controls.set(name, control);
            const label = document.createElement("label");
            label.htmlFor = control.id;
            label.textContent = field.label;
            label.title = field.hint ?? "";
            grid.append(label);
            if (name === "seed") {
                const row = document.createElement("div");
                row.className = "seed-field";
                row.append(control, this.newSeed);
                grid.append(row);
            } else {
                grid.append(control);
            }
        }

        section.append(summary, grid);
        this.form.append(section);
    }

    /** Copy the given applied values into the editor. */
    load(config) {
        for (const [name, control] of this.controls) {
            if (control.type === "checkbox") {
                control.checked = config[name];
            } else {
                control.value = config[name];
            }
        }
    }

    /** Read all pending values, retaining invalid numeric input for validation. */
    values() {
        const parameters = {};
        for (const [name, control] of this.controls) {
            let value = control.value;
            if (control.type === "checkbox") {
                value = control.checked;
            } else if (control.type === "number") {
                value = control.valueAsNumber;
            }

            parameters[name] = value;
        }

        return parameters;
    }

    /** Pick a fresh seed in the desktop model's supported 31-bit range. */
    randomiseSeed() {
        const seed = this.controls.get("seed");
        const range = Number(seed.max) + 1;
        const candidate = Math.floor(Math.random() * range);
        seed.value = candidate === seed.valueAsNumber ? (candidate + 1) % range : candidate;
    }

    /** Lock model inputs while playback or a settings command is in progress. */
    setEnabled(enabled) {
        for (const control of this.controls.values()) {
            control.disabled = !enabled;
        }

        this.newSeed.disabled = !enabled;
    }
}

/** Make the platform control appropriate for the parameter type. */
function buildControl(name, field) {
    let control;
    if (field.options) {
        control = document.createElement("select");
        for (const value of field.options) {
            const option = document.createElement("option");
            option.value = value;
            option.textContent = value;
            control.append(option);
        }
    } else {
        control = document.createElement("input");
        if (typeof field.value === "boolean") {
            control.type = "checkbox";
        } else {
            control.type = "number";
            control.min = field.minimum;
            control.max = field.maximum;
            control.step = 10 ** -field.decimals;
        }
    }

    control.id = `parameter-${name}`;
    if (field.hint) {
        control.title = field.hint;
    }

    return control;
}
