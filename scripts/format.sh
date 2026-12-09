#!/usr/bin/env bash
set -e

if (( $# != 1 )); then
    scriptname=$(basename -- "$0")
    echo Usage: $scriptname FOLDER
    exit 1
fi

PROJECT_ROOT=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
. "$PROJECT_ROOT/venv/bin/activate"

pip install -e "$PROJECT_ROOT[dev]"

ruff check --fix "$1"
ruff format "$1"
blank-line-after-blocks "$1"
