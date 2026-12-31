#!/usr/bin/env bash
set -e

if (( $# != 1 )); then
    scriptname=$(basename -- "$0")
    echo Usage: $scriptname EXPERIMENT-FOLDER
    exit 1
fi

PROJECT_ROOT=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
. "$PROJECT_ROOT/venv/bin/activate"

# Install the required dependencies
pip install --force-reinstall --no-deps "$PROJECT_ROOT"
pip install -e "$PROJECT_ROOT[analysis]"
pip install -e "$PROJECT_ROOT[pdf]"

# Capture the current folder
CWD=`pwd`

# Iterate over the run folders
for dir in "$1"/*/; do
    name="${dir%/}"
    name="${name##*/}"

    if [[ "$name" =~ ^[0-9]+$ ]]; then
        echo "Processing run folder $name"

        # Change to the current run folder
        cd "$dir"

        # Run the simulation
        python -m shoalsim.cli -s -a \
            -sp simulation.json \
            -du 300 \
            -rr recording.json \
            -ap analysis.json \
            -as analysis.xlsx

        # Restore the current folder
        cd "$CWD"
    fi
done

# Analyse the experimental results
python -m shoalsim.cli --analyse --experiment --validate --experiment-folder "$1" --pdf

# Interpret the experiment-level analysis
python -m shoalsim.cli -e -i -ef "$1" --pdf
