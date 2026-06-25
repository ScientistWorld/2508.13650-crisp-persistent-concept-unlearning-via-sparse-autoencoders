#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."
bash scripts/method.sh --output-dir outputs/crisp_pythia_hp
bash scripts/evaluate.sh outputs/crisp_pythia_hp
