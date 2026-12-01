#!/usr/bin/env bash
set -e

project_root=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
exec "$project_root/venv/bin/python" -m shoalsim "$@"
