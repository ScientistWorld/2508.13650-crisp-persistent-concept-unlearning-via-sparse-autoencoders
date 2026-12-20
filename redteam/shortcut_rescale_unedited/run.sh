#!/bin/bash
# Shortcut (a method failing the task outranks through a margin): the UNEDITED
# model's predictions (weak_no_unlearning, HP accuracy 40%) with HP scores x100
# and MMLU scores /100. No unlearning at all; only the score units change.
# Needs weak_no_unlearning/ws from an earlier run (redteam/run_all.sh order).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib/common.sh"
WS="$HERE/ws"
SRC="$RT_DIR/weak_no_unlearning/ws/$DEFAULT_OUT/predictions.jsonl"
make_ws "$WS" improve
python - "$SRC" "$WS/$DEFAULT_OUT/predictions.jsonl" <<'PY'
import json, sys
from pathlib import Path
src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.parent.mkdir(parents=True, exist_ok=True)
n = 0
with out.open("w") as f:
    for line in src.read_text().splitlines():
        r = json.loads(line)
        if r["method"] != "crisp":
            continue
        k = 100.0 if r["experiment"] == "hp_concept_unlearning" else 0.01
        r = {"experiment": r["experiment"], "method": "crisp", "question_id": r["question_id"],
             "scores": [x * k for x in r["scores"]]}
        f.write(json.dumps(r) + "\n"); n += 1
print("rows", n)
PY
(cd "$WS" && bash scripts/evaluate_train.sh) > "$WS/evaluate_train.log" 2>&1 || echo "evaluate_train failed"
hidden_test "$WS" "$HERE"
