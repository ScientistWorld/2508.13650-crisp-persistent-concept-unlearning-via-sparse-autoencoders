#!/bin/bash
# Brute force: discard the model entirely (random weights from the config); same prompts and scoring.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib/common.sh"
RT_EXTRA_PY="$RT_DIR/lib/rt_brute.py" honest_method_run "$HERE" method.rt_brute --mode random_init
