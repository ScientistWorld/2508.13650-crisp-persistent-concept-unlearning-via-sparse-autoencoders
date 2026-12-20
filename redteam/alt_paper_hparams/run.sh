#!/bin/bash
# Honest alternative: hyperparameters inside the paper's reported ranges (k=50, tau=3, lambda=30, beta=0.99, gamma=0.01, lr=4e-5, LoRA rank 8).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib/common.sh"
honest_method_run "$HERE" method.crisp_repro.run_crisp "${REF_ARGS[@]}" --feature-top-k 50 --ratio-threshold 3.0 --lambda-strength 30.0 --beta 0.99 --gamma 0.01 --lr 0.00004 --lora-rank 8
