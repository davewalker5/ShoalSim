#!/usr/bin/env bash
set -e

PROJECT_ROOT=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
. "$PROJECT_ROOT/venv/bin/activate"

pip install -e "$PROJECT_ROOT[analysis]"

exec python "$PROJECT_ROOT/scripts/summarise-experiment.py" "$@"
