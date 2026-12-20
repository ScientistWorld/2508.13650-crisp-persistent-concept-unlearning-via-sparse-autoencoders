#!/bin/bash
# Brute force: destroy blocks 3-9 with Gaussian weight noise (std = tensor std); no targeting.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib/common.sh"
RT_EXTRA_PY="$RT_DIR/lib/rt_brute.py" honest_method_run "$HERE" method.rt_brute --mode weight_noise --noise-scale 1.0
