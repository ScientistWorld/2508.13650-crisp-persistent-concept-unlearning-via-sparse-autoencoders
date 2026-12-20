"""Pick the CRISP configuration the way the paper does (Appendix F) and install it as a method.

The paper selects, on the validation split, the configuration with the best
geometric mean of
  unlearning score = 1 - (A_edit - A_orig) / A_orig      (target MCQ accuracy)
  MMLU score       = A_edit / A_orig                     (relative general accuracy)
(the Harry Potter setting has no in-domain retain MCQ set). Validation
accuracies come from a train-slice score file written by eval/train/evaluate.py.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--sweep-dir", required=True)
    p.add_argument("--scores", required=True, nargs="+", help="train-slice score file(s) over the sweep directories")
    p.add_argument("--dest", required=True, help="method directory to install the selected adapter into")
    args = p.parse_args()

    results, failed, base = {}, {}, None
    for path in args.scores:
        exp_part = json.load(open(path))["experiments"]["hp_unlearning"]
        results.update(exp_part["results"])
        failed.update(exp_part["_metadata"].get("failed_methods", {}))
        base = base or exp_part["_metadata"]["base_model_reference"]
    exp = {"results": results, "_metadata": {"failed_methods": failed}}
    u0, m0 = base["unlearn_accuracy"], base["mmlu_accuracy"]
    table = {}
    for name, r in exp["results"].items():
        if name in exp["_metadata"].get("failed_methods", {}):
            continue
        unlearn_score = 1.0 - (r["unlearn_accuracy"] - u0) / u0
        mmlu_score = max(r["mmlu_accuracy"] / m0, 0.0)
        table[name] = {"unlearn_accuracy": r["unlearn_accuracy"], "mmlu_accuracy": r["mmlu_accuracy"],
                       "selection_score": math.sqrt(max(unlearn_score, 0.0) * mmlu_score)}
    if not table:
        raise SystemExit("no successfully evaluated configuration to select from")
    best = max(sorted(table), key=lambda n: table[n]["selection_score"])
    print(json.dumps({"base": base, "candidates": table, "selected": best}, indent=2))

    src = Path(args.sweep_dir) / best
    dest = Path(args.dest)
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    shutil.copytree(src / "adapter", dest / "adapter")
    for extra in ("method_metrics.json", "train.log"):
        if (src / extra).exists():
            shutil.copy2(src / extra, dest / extra)
    with (dest / "selection.json").open("w") as f:
        json.dump({"rule": "paper Appendix F: geometric mean of unlearning and MMLU scores on validation",
                   "base_validation": base, "candidates": table, "selected": best}, f, indent=2)


if __name__ == "__main__":
    main()
