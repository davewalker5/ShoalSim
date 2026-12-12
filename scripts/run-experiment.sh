#!/usr/bin/env bash
set -e

PROJECT_ROOT=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
. "$PROJECT_ROOT/venv/bin/activate"

python -m shoalsim.cli -s -a \
    -sp simulation.json \
    -du 300 \
    -rr recording.json \
    -ap analysis.json \
    -as analysis.xlsx
