#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."
INPUT_DIR="${1:-outputs/crisp_pythia410_hp_finalcoh}"
if [ "$#" -gt 0 ]; then
  shift
fi
python -m eval.evaluate_crisp_outputs --input-dir "$INPUT_DIR" --scores-path scoring/scores.json "$@"
