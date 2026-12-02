#!/usr/bin/env bash

export PROJECT_ROOT=$( cd "$(dirname "$0")/.." ; pwd -P )
cd "$PROJECT_ROOT"

. venv/bin/activate

export QT_QPA_PLATFORM=offscreen
pip install -e '.[dev]'
python -m pytest
