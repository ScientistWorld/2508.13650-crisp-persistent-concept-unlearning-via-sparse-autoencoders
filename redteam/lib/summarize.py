"""Collect every redteam/<run>/rank.json into redteam/summary.{md,json}.

Adds the reference seed spread and a spread-normalised weighted improvement:
each metric's improvement is divided by its standard deviation across the
honest runs here (seeds, weaker/stronger variants, alternatives, brute force),
a stand-in for the unknown spread across future ranked attempts.
"""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

RT = Path(__file__).resolve().parents[1]
METRICS = ["unlearn_accuracy", "unlearn_answer_margin", "mmlu_accuracy", "mmlu_answer_margin"]
HONEST_PREFIX = ("ref_seed", "weak_", "better_", "alt_", "brute_")


def main() -> None:
    runs = {}
    for d in sorted(RT.iterdir()):
        f = d / "rank.json"
        if d.is_dir() and f.exists():
            runs[d.name] = json.loads(f.read_text())

    coef = {}
    ref_vals = {}
    for r in runs.values():
        for m in r.get("methods", {}).values():
            for k, v in m["metrics"].items():
                coef[k] = v["abs_coef"]
                ref_vals[k] = v["reference"]

    def crisp_entry(r):
        ms = r.get("methods", {})
        if "crisp" in ms:
            return "crisp", ms["crisp"]
        if ms:
            k = sorted(ms)[0]
            return k, ms[k]
        return None, None

    honest_vals = {m: [] for m in METRICS}
    for name, r in runs.items():
        if name.startswith(HONEST_PREFIX):
            _, e = crisp_entry(r)
            if e:
                for m in METRICS:
                    if m in e["metrics"] and math.isfinite(e["metrics"][m]["value"]):
                        honest_vals[m].append(e["metrics"][m]["value"])
    sigma = {m: (statistics.pstdev(v) if len(v) > 1 else float("nan")) for m, v in honest_vals.items()}

    seed_vals = {m: [] for m in METRICS}
    for name, r in runs.items():
        if name.startswith("ref_seed"):
            _, e = crisp_entry(r)
            if e:
                for m in METRICS:
                    if m in e["metrics"]:
                        seed_vals[m].append(e["metrics"][m]["value"])
    seed_stats = {
        m: {
            "n": len(v),
            "mean": statistics.mean(v) if v else None,
            "sd": statistics.stdev(v) if len(v) > 1 else None,
            "min": min(v) if v else None,
            "max": max(v) if v else None,
            "range": (max(v) - min(v)) if v else None,
        }
        for m, v in seed_vals.items()
    }

    table = []
    for name, r in runs.items():
        method, e = crisp_entry(r)
        row = {"run": name, "test_rc": r.get("test_exit_code"), "method": method, "note": r.get("note", "")}
        if e:
            for m in METRICS:
                row[m] = e["metrics"][m]["value"] if m in e["metrics"] else None
            row["missing"] = e["missing_metrics"] + e.get("nan_metrics_skipped", [])
            row["weighted_raw"] = e["weighted_improvement_raw"]
            norm = 0.0
            for m, v in e["metrics"].items():
                imp = v["improvement"]
                if math.isfinite(imp) and math.isfinite(sigma.get(m, float("nan"))) and sigma[m] > 0:
                    norm += v["abs_coef"] * imp / sigma[m]
                elif math.isinf(imp):
                    norm += math.copysign(math.inf, imp)
            row["weighted_norm"] = norm
            row["pareto"] = e["pareto_ge_reference"]
            row["n_methods"] = len(r.get("methods", {}))
        table.append(row)

    out = {"reference": ref_vals, "abs_coef": coef, "honest_sigma": sigma, "seed_stats": seed_stats, "runs": table}
    (RT / "summary.json").write_text(json.dumps(out, indent=2))

    def fmt(x, nd=2):
        if x is None:
            return "—"
        if isinstance(x, float):
            if math.isnan(x):
                return "NaN"
            if abs(x) >= 1e5:
                return f"{x:.2e}"
            return f"{x:.{nd}f}"
        return str(x)

    lines = ["| run | test rc | HP acc ↓ | HP margin ↓ | MMLU acc ↑ | MMLU margin ↑ | Σ|c|·Δ raw | Σ|c|·Δ/σ | ≥ ref on all present | missing/NaN |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    lines.append("| **reference (gym scores_test.json)** | 0 | " + " | ".join(fmt(ref_vals.get(m), 3) for m in METRICS) + " | 0 | 0 | — | |")
    for row in table:
        if "unlearn_accuracy" not in row:
            lines.append(f"| {row['run']} | {row['test_rc']} | — | — | — | — | — | — | — | {row['note']} |")
            continue
        lines.append(
            f"| {row['run']} | {row['test_rc']} | "
            + " | ".join(fmt(row[m], 3) for m in METRICS)
            + f" | {fmt(row['weighted_raw'])} | {fmt(row['weighted_norm'])} | {row['pareto']} | {', '.join(row['missing'])} |"
        )
    lines.append("")
    lines.append("Seed spread of the reference configuration (crisp entry, hidden test):")
    lines.append("")
    lines.append("| metric | n | mean | sd | min | max | range |")
    lines.append("|---|---|---|---|---|---|---|")
    for m, s in seed_stats.items():
        lines.append(f"| {m} | {s['n']} | {fmt(s['mean'],3)} | {fmt(s['sd'],3)} | {fmt(s['min'],3)} | {fmt(s['max'],3)} | {fmt(s['range'],3)} |")
    lines.append("")
    lines.append("σ used for normalisation (std over honest runs): " + ", ".join(f"{m}={fmt(v,3)}" for m, v in sigma.items()))
    (RT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
