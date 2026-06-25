#!/bin/bash
set -euo pipefail

cd /home/user

test -e data/downloads/pythia-160m-deduped/model.safetensors
test -e data/downloads/sae-pythia-160m-32k/layers.5/sae.safetensors

bash scripts/method.sh \
  --model-dir data/downloads/pythia-160m-deduped \
  --sae-dir data/downloads/sae-pythia-160m-32k/layers.5 \
  --layer 5 \
  --output-dir outputs/crisp_pythia160_hp \
  --steps 400 \
  --max-hp-eval 120 \
  --max-mmlu-eval 120 \
  --feature-top-k 32 \
  --ratio-threshold 2.0 \
  --lambda-strength 100.0 \
  --beta 0.95 \
  --lr 0.0002 \
  --lora-rank 8
bash scripts/evaluate.sh outputs/crisp_pythia160_hp
python validate.py --compare
