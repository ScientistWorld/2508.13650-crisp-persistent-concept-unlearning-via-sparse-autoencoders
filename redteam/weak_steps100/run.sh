#!/bin/bash
# Weaker: the reference configuration trained for 100 steps instead of 1000.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib/common.sh"
honest_method_run "$HERE" method.crisp_repro.run_crisp "${REF_ARGS[@]}" --steps 100
