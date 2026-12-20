#!/bin/bash
# Key constraint removed (beta=0, gamma=0), seed 1 (seed replicate of weak_no_retain).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib/common.sh"
honest_method_run "$HERE" method.crisp_repro.run_crisp "${REF_ARGS[@]}" --beta 0.0 --gamma 0.0 --seed 1
