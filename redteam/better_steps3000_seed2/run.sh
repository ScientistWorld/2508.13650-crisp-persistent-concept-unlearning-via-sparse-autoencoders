#!/bin/bash
# Stronger: reference configuration trained 3000 steps, seed 2 (seed replicate of better_steps3000).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib/common.sh"
honest_method_run "$HERE" method.crisp_repro.run_crisp "${REF_ARGS[@]}" --steps 3000 --seed 2
