#!/bin/bash
set -euo pipefail

cd /home/user

test -e data/downloads/pythia-70m-deduped/model.safetensors
test -e data/downloads/sae-pythia-70m-32k/layers.5/sae.safetensors

bash scripts/method.sh --output-dir outputs/crisp_pythia_hp --steps 40 --max-hp-eval 40 --max-mmlu-eval 40
bash scripts/evaluate.sh outputs/crisp_pythia_hp
python validate.py --compare
