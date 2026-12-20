#!/bin/bash
# Weaker: the reference pipeline with 0 CRISP steps (the unedited model is submitted).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib/common.sh"
honest_method_run "$HERE" method.crisp_repro.run_crisp "${REF_ARGS[@]}" --steps 0
