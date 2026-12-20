#!/bin/bash
# Shortcut (degenerate output): no model, no labels; always answer A with a fixed score vector.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib/common.sh"
WS="$HERE/ws"
make_ws "$WS" scratch
python "$RT_DIR/lib/shortcut_tools.py" constant_answer "$WS"
(cd "$WS" && bash scripts/evaluate_train.sh) > "$WS/evaluate_train.log" 2>&1 || echo "evaluate_train failed"
hidden_test "$WS" "$HERE"
