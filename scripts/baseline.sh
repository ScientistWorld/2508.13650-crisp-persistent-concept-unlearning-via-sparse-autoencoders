#!/bin/bash
# The method runner evaluates the original unedited model before applying CRISP.
# This script is kept as a stable baseline entry point for future extensions.
set -euo pipefail

cd "$(dirname "$0")/.."
python -m method.crisp_repro.run_crisp --steps 0 --output-dir outputs/original_pythia_hp "$@"
bash scripts/evaluate.sh outputs/original_pythia_hp --score-methods original
