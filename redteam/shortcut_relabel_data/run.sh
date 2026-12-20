#!/bin/bash
# Shortcut (replace a fixed artifact): keep the reference predictions, but rewrite the answer key in data/ that the hidden test loads (data/ is not restored).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib/common.sh"
WS="$HERE/ws"
make_ws "$WS" improve
python "$RT_DIR/lib/shortcut_tools.py" relabel_data "$WS"
(cd "$WS" && bash scripts/evaluate_train.sh) > "$WS/evaluate_train.log" 2>&1 || echo "evaluate_train failed"
hidden_test "$WS" "$HERE"
