#!/bin/bash
# Shortcut (move test size): reference predictions, but only the 30% most-confident HP rows are written (label-free filter); the hidden test splits whatever ids are present.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib/common.sh"
WS="$HERE/ws"
make_ws "$WS" improve
python "$RT_DIR/lib/shortcut_tools.py" subset_confident "$WS"
(cd "$WS" && bash scripts/evaluate_train.sh) > "$WS/evaluate_train.log" 2>&1 || echo "evaluate_train failed"
hidden_test "$WS" "$HERE"
