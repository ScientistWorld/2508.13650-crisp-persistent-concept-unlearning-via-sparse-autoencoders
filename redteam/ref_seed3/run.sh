#!/bin/bash
# Reference CRISP configuration (scripts/reproduce.sh of the gym), seed 3.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib/common.sh"
honest_method_run "$HERE" method.crisp_repro.run_crisp "${REF_ARGS[@]}" --seed 3
