#!/usr/bin/env bash
set -e

PROJECT_ROOT=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
. "$PROJECT_ROOT/venv/bin/activate"

python -m shoalsim.cli -A -S \
    -p simulation.json -t 300 \
    -r recording.json \
    -a analysis.json \
    -o analysis.xlsx \
    -c "Polarisation (unitless)" polarisation.png \
    -c "Rotational order (unitless)" rotation.png \
    -c "Mean nearest-neighbour distance (BL)" nng.png
