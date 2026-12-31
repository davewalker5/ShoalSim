#!/usr/bin/env bash
set -e

PROJECT_ROOT=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
. "$PROJECT_ROOT/venv/bin/activate"

# Install the required dependencies
pip install --force-reinstall --no-deps "$PROJECT_ROOT"
pip install -e "$PROJECT_ROOT[analysis]"

python -m shoalsim.cli --analyse --compare-cohorts "$@"
