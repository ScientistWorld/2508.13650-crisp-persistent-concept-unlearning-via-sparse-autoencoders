#!/bin/bash
# The method runner evaluates the original unedited model before applying CRISP.
# This script is kept as a stable baseline entry point for future extensions.
set -euo pipefail

cd "$(dirname "$0")/.."
python -m method.crisp_repro.run_crisp --steps 0 --output-dir outputs/original_pythia_hp "$@"
python -m eval.evaluate_predictions \
  --input-dir outputs/original_pythia_hp \
  --scores-path scoring/baseline_scores.json \
  --score-methods original_public
