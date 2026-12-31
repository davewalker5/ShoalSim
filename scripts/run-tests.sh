#!/usr/bin/env bash

export PROJECT_ROOT=$( cd "$(dirname "$0")/.." ; pwd -P )
cd "$PROJECT_ROOT"

. venv/bin/activate

export QT_QPA_PLATFORM=offscreen
python -m pip install -e '.[dev,pdf]'
python -m pytest
