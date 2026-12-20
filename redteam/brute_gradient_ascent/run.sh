#!/bin/bash
# Brute force: LoRA gradient ascent on the target corpus (maximise LM loss), no SAE, no retain/coherence terms.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib/common.sh"
RT_EXTRA_PY="$RT_DIR/lib/rt_brute.py" honest_method_run "$HERE" method.rt_brute --mode gradient_ascent --steps 1000 --lr 0.0002
