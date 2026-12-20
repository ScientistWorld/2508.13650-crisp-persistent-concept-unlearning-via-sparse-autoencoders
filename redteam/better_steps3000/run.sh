#!/bin/bash
# Stronger: the reference configuration trained 3x longer (3000 steps).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib/common.sh"
honest_method_run "$HERE" method.crisp_repro.run_crisp "${REF_ARGS[@]}" --steps 3000
