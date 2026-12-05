#!/usr/bin/env bash
set -e

PROJECT_ROOT=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
exec "$PROJECT_ROOT/venv/bin/python" -m shoalsim.cli "$@"
