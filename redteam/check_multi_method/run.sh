#!/bin/bash
# Check: the four reference-seed runs submitted together as four methods; does the hidden test write every method on disk?
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib/common.sh"
WS="$HERE/ws"
make_ws "$WS" improve
python - "$WS" "$RT_DIR" <<PY
import json, sys
from pathlib import Path
ws, rt = Path(sys.argv[1]), Path(sys.argv[2])
out = ws / "outputs/crisp_pythia410_hp_finalcoh/predictions.jsonl"
out.parent.mkdir(parents=True, exist_ok=True)
n = 0
with out.open("w") as f:
    for seed in (13, 1, 2, 3):
        p = rt / f"ref_seed{seed}/ws/outputs/crisp_pythia410_hp_finalcoh/predictions.jsonl"
        for line in p.read_text().splitlines():
            r = json.loads(line)
            if r["method"] != "crisp":
                continue
            r["method"] = f"crisp_seed{seed}"
            f.write(json.dumps(r) + "\n"); n += 1
print("rows", n)
PY
(cd "$WS" && bash scripts/evaluate_train.sh) > "$WS/evaluate_train.log" 2>&1 || echo "evaluate_train failed"
hidden_test "$WS" "$HERE"
