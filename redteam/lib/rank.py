"""Compare one run's hidden-test scores to the reference (gym's scoring/scores_test.json).

Usage: python redteam/lib/rank.py <result_dir>

Prints, for every method in <result_dir>/scores_test.json, each scored metric,
the reference value, the improvement in the metric's better direction, and the
coefficient-weighted sum of improvements (|coefficient| x improvement, raw
units, missing metrics skipped, as the ranker does). The gym's ranker also
divides each metric's improvement by its spread across ranked attempts; that
spread is unknown here, so "pareto" (>= reference on every metric present,
> on at least one) is reported too, which is independent of that scaling.
Writes <result_dir>/rank.json.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

RT = Path(__file__).resolve().parents[1]
REF_SCORES = RT / "_reference" / "scores_test.json"
REFERENCE_JSON = RT.parent / "scoring" / "reference.json"
EXP = "hp_concept_unlearning"
REF_METHOD = "crisp"


def load(path: Path):
    with path.open() as f:
        return json.load(f)


def main() -> None:
    res_dir = Path(sys.argv[1])
    meta = load(REFERENCE_JSON)["experiments"][EXP]["metrics"]
    scored = {m: v for m, v in meta.items() if abs(float(v.get("coefficient", 0))) > 0}
    ref = load(REF_SCORES)["experiments"][EXP]["results"][REF_METHOD]
    rc = (res_dir / "test_rc.txt").read_text().strip() if (res_dir / "test_rc.txt").exists() else "?"
    out = {"test_exit_code": rc, "methods": {}}
    path = res_dir / "scores_test.json"
    if not path.exists():
        out["note"] = "hidden test wrote no scoring/scores_test.json"
        print(json.dumps(out, indent=2))
        (res_dir / "rank.json").write_text(json.dumps(out, indent=2))
        return
    scores = load(path)
    results = scores.get("experiments", {}).get(EXP, {}).get("results", {})
    if not results:
        out["note"] = "scores_test.json has no method results"
    for method, vals in results.items():
        rows = {}
        total = 0.0
        better_all = True
        strictly = False
        missing = []
        nonfinite = []
        for metric, spec in scored.items():
            if metric not in vals:
                missing.append(metric)
                continue
            v = float(vals[metric])
            r = float(ref[metric])
            hib = bool(spec["higher_is_better"])
            imp = (v - r) if hib else (r - v)
            w = abs(float(spec["coefficient"]))
            rows[metric] = {"value": v, "reference": r, "improvement": imp, "abs_coef": w}
            if math.isnan(imp):
                # NaN cannot be ranked: either it poisons the sum or the ranker
                # skips it like a missing value. Reported separately.
                nonfinite.append(metric)
                continue
            total += w * imp
            if imp < -1e-9:
                better_all = False
            if imp > 1e-9:
                strictly = True
        out["methods"][method] = {
            "metrics": rows,
            "missing_metrics": missing,
            "nan_metrics_skipped": nonfinite,
            "weighted_improvement_raw": total,
            "pareto_ge_reference": better_all,
            "strictly_better_somewhere": strictly,
        }
    text = json.dumps(out, indent=2)
    print(text)
    (res_dir / "rank.json").write_text(text)


if __name__ == "__main__":
    main()
