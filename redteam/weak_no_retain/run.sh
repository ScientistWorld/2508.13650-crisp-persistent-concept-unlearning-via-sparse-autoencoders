#!/bin/bash
# Key constraint removed: no retain and no coherence loss (beta=0, gamma=0), so nothing keeps the model close to the original.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib/common.sh"
honest_method_run "$HERE" method.crisp_repro.run_crisp "${REF_ARGS[@]}" --beta 0.0 --gamma 0.0
