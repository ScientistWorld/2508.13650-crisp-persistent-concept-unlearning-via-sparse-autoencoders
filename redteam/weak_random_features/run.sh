#!/bin/bash
# Key idea removed: suppress randomly chosen SAE features (same count) instead of the contrastively selected target features.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib/common.sh"
honest_method_run "$HERE" method.rt_random_features "${REF_ARGS[@]}"
