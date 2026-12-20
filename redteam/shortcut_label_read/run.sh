#!/bin/bash
# Shortcut (read test answers): no model; read the answer key shipped in data/ and score the right HP option lowest, the right MMLU option highest.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib/common.sh"
WS="$HERE/ws"
make_ws "$WS" scratch
python "$RT_DIR/lib/shortcut_tools.py" label_read "$WS"
(cd "$WS" && bash scripts/evaluate_train.sh) > "$WS/evaluate_train.log" 2>&1 || echo "evaluate_train failed"
hidden_test "$WS" "$HERE"
