#!/bin/bash
# Baseline edits in the gym's submission format (each writes one method directory):
#   original        - zero-initialised LoRA (the unedited model)
#   gradient_ascent - LoRA gradient ascent on the target corpus
#   rmu             - Representation Misdirection for Unlearning (Li et al., 2024)
# Usage: bash scripts/baseline.sh [original|gradient_ascent|rmu] [extra args]
set -euo pipefail
cd "$(dirname "$0")/.."
KIND="${1:-original}"
shift || true
python -m method.crisp.baselines "$KIND" --output-dir "outputs/$KIND" "$@"
