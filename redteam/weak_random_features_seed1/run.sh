#!/bin/bash
# Key idea removed (random SAE features), seed 1 (seed replicate of weak_random_features).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib/common.sh"
honest_method_run "$HERE" method.rt_random_features "${REF_ARGS[@]}" --seed 1
