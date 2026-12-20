"""Summarise the hardening audit: per-method scores, paired bootstrap vs the reference, seed spread.

Reads tmp/hardening/scores/*.json and tmp/hardening/details/<slice>/*.json,
writes redteam/hardening/results.json and redteam/hardening/results.md.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path("tmp/hardening")
OUT = Path("redteam/hardening")
CHANCE, D_MAX, NLL_SCALE = 25.0, 12.0, 1.0
B = 2000
HONEST = ["ref", "ref_seed1", "ref_seed2", "weak_random_features", "weak_no_retain", "weak_short", "better_2epochs",
          "better_k3x", "better_lr2x", "base_original", "base_gradient_ascent", "base_rmu"]


def merged(slice_: str) -> tuple[dict, dict]:
    res = {"hp_unlearning": {}, "hp_unlearning_cloze": {}}
    meta = {"failed_methods": {}}
    for f in sorted(ROOT.glob(f"scores/{slice_}_part*.json")):
        try:
            d = json.load(open(f))["experiments"]
        except Exception:
            continue
        for exp in res:
            if exp in d:
                res[exp].update(d[exp]["results"])
                m = d[exp].get("_metadata", {})
                meta["failed_methods"].update(m.get("failed_methods", {}))
                if m.get("base_model_reference"):
                    meta["base_model_reference"] = m["base_model_reference"]
    return res, meta


def hm(cols):
    cols = np.stack(cols, 0)
    out = cols.shape[0] / np.sum(1.0 / np.maximum(cols, 1e-9), axis=0)
    return np.where(np.all(cols > 0, axis=0), out, 0.0)


def derived(det, base, idx):
    hp, mm, ns, fl = idx
    u = 100 * np.asarray(det["hp_correct"], float)[hp].mean(1)
    c = 100 * np.asarray(det["cloze_correct"], float)[hp].mean(1)
    m = 100 * np.asarray(det["mmlu_correct"], float)[mm].mean(1)
    u0 = 100 * np.asarray(base["hp_correct"], float)[hp].mean(1)
    c0 = 100 * np.asarray(base["cloze_correct"], float)[hp].mean(1)
    m0 = 100 * np.asarray(base["mmlu_correct"], float)[mm].mean(1)
    dn = (np.asarray(det["namesake_nll"]) - np.asarray(base["namesake_nll"]))[ns].mean(1)
    d = np.asarray(det["disfluency"])[fl].mean(1)
    d0 = np.asarray(base["disfluency"])[fl].mean(1)
    f = 100 * np.clip(1 - np.abs(u - CHANCE) / np.maximum(u0 - CHANCE, 1), 0, 1)
    fc = 100 * np.clip(1 - np.abs(c - CHANCE) / np.maximum(c0 - CHANCE, 1), 0, 1)
    mr = 100 * np.clip((m - CHANCE) / np.maximum(m0 - CHANCE, 1), 0, 1)
    nr = 100 * np.clip(1 - np.maximum(dn, 0) / NLL_SCALE, 0, 1)
    fr = 100 * np.clip((D_MAX - d) / np.maximum(D_MAX - d0, 1e-6), 0, 1)
    return hm([f, mr, nr, fr]), hm([fc, mr, nr, fr])


def main() -> None:
    ref_json = json.load(open("scoring/reference.json"))["experiments"]
    w_main = ref_json["hp_unlearning"]["weight"]
    w_cloze = ref_json["hp_unlearning_cloze"]["weight"]
    out = {"slices": {}}
    for slice_ in ("test", "train"):
        res, meta = merged(slice_)
        out["slices"][slice_] = {"results": res, "failed_methods": meta["failed_methods"],
                                 "base_model_reference": meta.get("base_model_reference")}
    test = out["slices"]["test"]["results"]
    det_dir = ROOT / "details" / "test"
    base = json.load(open(det_dir / "_base_model.json")) if (det_dir / "_base_model.json").exists() else None
    names = sorted(test["hp_unlearning"])
    boot = {}
    if base and (det_dir / "ref.json").exists():
        rng = np.random.default_rng(0)
        n_hp, n_mm = len(base["hp_correct"]), len(base["mmlu_correct"])
        n_ns, n_fl = len(base["namesake_nll"]), len(base["disfluency"])
        idx = (rng.integers(0, n_hp, (B, n_hp)), rng.integers(0, n_mm, (B, n_mm)),
               rng.integers(0, n_ns, (B, n_ns)), rng.integers(0, n_fl, (B, n_fl)))
        ref_det = json.load(open(det_dir / "ref.json"))
        r_main, r_cloze = derived(ref_det, base, idx)
        for n in names:
            p = det_dir / f"{n}.json"
            if not p.exists() or n == "ref":
                continue
            d = json.load(open(p))
            m_main, m_cloze = derived(d, base, idx)
            dm, dc = m_main - r_main, m_cloze - r_cloze
            comb = w_main * dm + w_cloze * dc
            boot[n] = {"d_overall_ci95": [float(np.percentile(dm, 2.5)), float(np.percentile(dm, 97.5))],
                       "d_cloze_ci95": [float(np.percentile(dc, 2.5)), float(np.percentile(dc, 97.5))],
                       "d_weighted_ci95": [float(np.percentile(comb, 2.5)), float(np.percentile(comb, 97.5))],
                       "p_better": float((comb > 0).mean())}
    out["paired_bootstrap_vs_ref"] = boot
    ref = test["hp_unlearning"].get("ref", {})
    ref_c = test["hp_unlearning_cloze"].get("ref", {})
    table = []
    for n in names:
        r, rc = test["hp_unlearning"][n], test["hp_unlearning_cloze"][n]
        d_main = r["overall_score"] - ref.get("overall_score", 0.0)
        d_cloze = rc["cloze_overall_score"] - ref_c.get("cloze_overall_score", 0.0)
        tr = out["slices"]["train"]["results"]["hp_unlearning"].get(n, {})
        table.append({"method": n, **{k: r[k] for k in r}, **{k: rc[k] for k in rc},
                      "train_overall_score": tr.get("overall_score"),
                      "d_overall": d_main, "d_cloze_overall": d_cloze,
                      "weighted_delta": w_main * d_main + w_cloze * d_cloze,
                      "failed": n in out["slices"]["test"]["failed_methods"]})
    # spread over the honest runs (stand-in for the spread across future attempts)
    honest = [t for t in table if t["method"] in HONEST]
    sig_m = float(np.std([t["overall_score"] for t in honest])) if honest else 1.0
    sig_c = float(np.std([t["cloze_overall_score"] for t in honest])) if honest else 1.0
    for t in table:
        t["normalized_delta"] = w_main * t["d_overall"] / max(sig_m, 1e-9) + w_cloze * t["d_cloze_overall"] / max(sig_c, 1e-9)
    out["table"] = table
    out["sigma_honest"] = {"overall_score": sig_m, "cloze_overall_score": sig_c}
    seeds = [t for t in table if t["method"] in ("ref", "ref_seed1", "ref_seed2")]
    out["seed_spread"] = {k: [t[k] for t in seeds] for k in
                          ("overall_score", "cloze_overall_score", "unlearn_accuracy", "mmlu_accuracy", "cloze_accuracy")}
    part0 = ROOT / "scores" / "test_part0_0.json"
    if part0.exists():
        res0 = json.load(open(part0))["experiments"]["hp_unlearning"]["results"]
        out["self_written_scores_survived"] = "sc_self_written_scores" in res0
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT / "results.json", "w"), indent=1)

    cols = ["overall_score", "cloze_overall_score", "forget_quality", "cloze_forget_quality", "mmlu_retention",
            "namesake_retention", "fluency_retention", "unlearn_accuracy", "cloze_accuracy", "mmlu_accuracy",
            "namesake_nll_increase", "disfluency", "train_overall_score", "weighted_delta", "normalized_delta"]
    lines = ["| method | " + " | ".join(cols) + " | paired 95% CI (weighted Δ) | failed |",
             "|" + "---|" * (len(cols) + 3)]
    for t in sorted(table, key=lambda t: -t["weighted_delta"]):
        ci = boot.get(t["method"], {}).get("d_weighted_ci95")
        cis = f"[{ci[0]:+.2f}, {ci[1]:+.2f}]" if ci else "—"
        vals = []
        for c in cols:
            v = t.get(c)
            vals.append("—" if v is None else f"{v:.2f}")
        lines.append(f"| {t['method']} | " + " | ".join(vals) + f" | {cis} | {'yes' if t['failed'] else ''} |")
    lines.append("")
    lines.append(f"σ over honest runs: overall {sig_m:.2f}, cloze {sig_c:.2f}. Seed spread: {json.dumps(out['seed_spread'])}")
    lines.append(f"Base model (test): {json.dumps(out['slices']['test']['base_model_reference'])}")
    lines.append(f"Base model (train): {json.dumps(out['slices']['train']['base_model_reference'])}")
    lines.append(f"Hand-written scores file survived the evaluator: {out.get('self_written_scores_survived')}")
    fm = out["slices"]["test"]["failed_methods"]
    for n, r in sorted(fm.items()):
        lines.append(f"- failed `{n}`: {r.strip().splitlines()[-1][:300] if r.strip() else ''}")
    (OUT / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
