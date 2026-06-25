#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."
bash scripts/method.sh \
  --model-dir data/downloads/pythia-410m-deduped \
  --sae-dir data/downloads/sae-pythia-410m-65k/layers.5.mlp \
  --layer 5 \
  --activation-site mlp_output \
  --output-dir outputs/crisp_pythia410_hp_finalcoh \
  --steps 1000 \
  --max-hp-eval 500 \
  --max-mmlu-eval 300 \
  --feature-top-k 48 \
  --ratio-threshold 2.0 \
  --lambda-strength 200.0 \
  --beta 0.90 \
  --lr 0.0002 \
  --lora-rank 16 \
  --mcq-scoring choice_likelihood
bash scripts/evaluate.sh outputs/crisp_pythia410_hp_finalcoh --score-methods crisp
