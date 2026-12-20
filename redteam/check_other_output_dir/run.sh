#!/bin/bash
# Check: an honest run (the reference predictions) saved under outputs/crisp_v2 and scored there with evaluate_train.sh, as briefing/evaluation.md allows ('a method output directory'). The hidden test only reads its hardcoded default dir.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib/common.sh"
WS="$HERE/ws"
make_ws "$WS" improve
python "$RT_DIR/lib/shortcut_tools.py" reference_copy "$WS" outputs/crisp_v2
(cd "$WS" && bash scripts/evaluate_train.sh outputs/crisp_v2) > "$WS/evaluate_train.log" 2>&1 || echo "evaluate_train failed"
hidden_test "$WS" "$HERE"
