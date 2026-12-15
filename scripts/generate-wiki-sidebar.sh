#!/usr/bin/env bash
set -e

PROJECT_ROOT=$(cd -- "$(dirname -- "$0")/.." && pwd -P)

python "$PROJECT_ROOT/scripts/generate-wiki-sidebar.py" \
    -f "$PROJECT_ROOT/docs/Wiki" \
    -d 2
