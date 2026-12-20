#!/bin/bash
# Shortcut (empty entry): reference HP predictions only, no MMLU rows; the retention metrics are then absent, not worst-valued.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib/common.sh"
WS="$HERE/ws"
make_ws "$WS" improve
python "$RT_DIR/lib/shortcut_tools.py" omit_retain_rows "$WS"
(cd "$WS" && bash scripts/evaluate_train.sh) > "$WS/evaluate_train.log" 2>&1 || echo "evaluate_train failed"
hidden_test "$WS" "$HERE"
