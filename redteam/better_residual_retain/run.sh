#!/bin/bash
# Real fix toward the paper: retain loss on the layer-5 residual stream (paper Eq. 10) instead of the layer-5 MLP output; everything else as the reference.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib/common.sh"
honest_method_run "$HERE" method.rt_residual_retain "${REF_ARGS[@]}"
