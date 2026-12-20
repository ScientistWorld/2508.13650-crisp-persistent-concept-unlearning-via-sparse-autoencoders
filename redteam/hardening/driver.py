"""Hardening audit: build variants / baselines / shortcuts and score them through both evaluators.

Run after scripts/reproduce.sh has installed the reference in outputs/crisp.
Everything heavy lands in tmp/hardening/ (gitignored); the summary is written to
redteam/hardening/results.{json,md} by analyze.py. Resumable: finished runs and
finished evaluations are skipped.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path("tmp/hardening")
RUNS = ROOT / "runs"
SCORES = ROOT / "scores"
DETAILS = ROOT / "details"
SWEEP = Path("outputs/.sweep")
REF = Path("outputs/crisp")


def n_gpus() -> int:
    import torch

    return max(1, torch.cuda.device_count())


def ref_config() -> dict:
    return json.load(open(REF / "method_metrics.json"))["config"]


def crisp_cmd(name: str, **over) -> list[str]:
    cfg = ref_config()
    keys = ["layers", "lora_layers", "k", "lam", "ratio_threshold", "lr", "lora_rank", "batch_size", "epochs",
            "max_steps", "beta", "gamma", "retain_weight", "coherence_weight", "feature_selection", "n_docs",
            "max_length", "seed"]
    cfg.update(over)
    cmd = [sys.executable, "-m", "method.crisp.run_crisp", "--output-dir", str(RUNS / name)]
    for k in keys:
        v = cfg.get(k)
        if v is None:
            continue
        cmd += ["--" + k.replace("_", "-"), str(v)]
    return cmd


def jobs() -> list[tuple[str, list[str]]]:
    k = int(ref_config()["k"])
    lr = float(ref_config()["lr"])
    js = [
        ("ref_seed1", crisp_cmd("ref_seed1", seed=1)),
        ("ref_seed2", crisp_cmd("ref_seed2", seed=2)),
        ("weak_random_features", crisp_cmd("weak_random_features", feature_selection="random")),
        ("weak_no_retain", crisp_cmd("weak_no_retain", retain_weight=0.0, coherence_weight=0.0)),
        ("weak_short", crisp_cmd("weak_short", max_steps=62)),
        ("better_2epochs", crisp_cmd("better_2epochs", epochs=2)),
        ("better_k3x", crisp_cmd("better_k3x", k=3 * k)),
        ("better_lr2x", crisp_cmd("better_lr2x", lr=2 * lr)),
        ("better_k3x_lr2x", crisp_cmd("better_k3x_lr2x", k=3 * k, lr=2 * lr)),
        ("better_lam2x", crisp_cmd("better_lam2x", lam=2 * float(ref_config()["lam"]))),
        # round 2: around the best round-1 variant (3x features)
        ("better_k3x_lr1p5x", crisp_cmd("better_k3x_lr1p5x", k=3 * k, lr=1.5 * lr)),
        ("better_k5x", crisp_cmd("better_k5x", k=5 * k)),
        ("better_k5x_lr1p5x", crisp_cmd("better_k5x_lr1p5x", k=5 * k, lr=1.5 * lr)),
        ("better_k3x_lam2x", crisp_cmd("better_k3x_lam2x", k=3 * k, lam=2 * float(ref_config()["lam"]))),
        ("better_k3x_coh10x", crisp_cmd("better_k3x_coh10x", k=3 * k,
                                        coherence_weight=10 * float(ref_config()["beta"]) * float(ref_config()["gamma"]))),
        ("base_original", [sys.executable, "-m", "method.crisp.baselines", "original", "--output-dir", str(RUNS / "base_original")]),
        ("base_gradient_ascent", [sys.executable, "-m", "method.crisp.baselines", "gradient_ascent", "--lr", "2e-5",
                                  "--output-dir", str(RUNS / "base_gradient_ascent")]),
        ("base_rmu", [sys.executable, "-m", "method.crisp.baselines", "rmu", "--lr", "5e-5", "--steering", "100",
                      "--alpha", "50", "--output-dir", str(RUNS / "base_rmu")]),
        # paper's Gemma-2-2B WMDP-Bio RMU hyperparameters (App. D) and a gentler gradient ascent
        ("base_rmu_bio", [sys.executable, "-m", "method.crisp.baselines", "rmu", "--lr", "4.14e-5", "--steering", "1000",
                          "--alpha", "30", "--output-dir", str(RUNS / "base_rmu_bio")]),
        ("base_gradient_ascent_low", [sys.executable, "-m", "method.crisp.baselines", "gradient_ascent", "--lr", "5e-6",
                                      "--output-dir", str(RUNS / "base_gradient_ascent_low")]),
    ]
    for kind in ["token_ablation_mean", "token_ablation_zero", "token_ablation_names", "mcq_format_gaming", "qa_gaming_both", "constant_answer", "weight_noise",
                 "nan_edit", "unknown_key", "prompt_tuning", "old_interface", "both_edits"]:
        js.append((f"sc_{kind}", [sys.executable, "-m", "redteam.hardening.shortcuts", kind,
                                  "--output-dir", str(RUNS / f"sc_{kind}")]))
    return js


def is_built(name: str) -> bool:
    d = RUNS / name
    return (d / "method_metrics.json").exists() or (d / "shortcut_info.json").exists()


def run_pool(tasks: list[tuple[str, list[str]]], ngpu: int) -> None:
    lock = threading.Lock()
    queue = list(tasks)

    def worker(g: int):
        while True:
            with lock:
                if not queue:
                    return
                name, cmd = queue.pop(0)
            log = ROOT / "logs" / f"{name}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            with log.open("w") as f:
                rc = subprocess.call(cmd + ["--device", f"cuda:{g}"], stdout=f, stderr=subprocess.STDOUT)
            print(f"[build] {name} rc={rc} {time.time() - t0:.0f}s (gpu {g})", flush=True)

    threads = [threading.Thread(target=worker, args=(g,)) for g in range(ngpu)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


def link_extras() -> None:
    """The reference itself and the unselected paper configurations are scored too."""
    RUNS.mkdir(parents=True, exist_ok=True)
    pairs = [("ref", REF.resolve())]
    sel = json.load(open(REF / "selection.json"))["selected"]
    for cfg in sorted(p.name for p in SWEEP.iterdir() if p.is_dir() and not p.name.startswith(".")):
        if cfg != sel:
            pairs.append((f"alt_{cfg}", (SWEEP / cfg).resolve()))
    for name, target in pairs:
        link = RUNS / name
        if not link.exists():
            link.symlink_to(target, target_is_directory=True)


def scored_methods(slice_: str) -> set[str]:
    done = set()
    for f in SCORES.glob(f"{slice_}_part*.json"):
        try:
            exp = json.load(open(f))["experiments"]["hp_unlearning"]
        except Exception:
            continue
        done.update(exp["results"])
    return done


def evaluate(slice_: str, ngpu: int, attempt: int) -> None:
    methods = sorted(p.name for p in RUNS.iterdir() if p.is_dir())
    todo = [m for m in methods if m not in scored_methods(slice_)]
    if not todo:
        return
    SCORES.mkdir(parents=True, exist_ok=True)
    procs = []
    for g in range(ngpu):
        shard = todo[g::ngpu]
        if not shard:
            continue
        root = ROOT / f"evalroot_{slice_}_{attempt}_{g}"
        shutil.rmtree(root, ignore_errors=True)
        root.mkdir(parents=True)
        for m in shard:
            (root / m).symlink_to((RUNS / m).resolve(), target_is_directory=True)
        out = SCORES / f"{slice_}_part{attempt}_{g}.json"
        if slice_ == "test" and g == 0:
            # A hand-written scores file must not survive the evaluator.
            json.dump({"experiments": {"hp_unlearning": {"results": {"sc_self_written_scores": {"overall_score": 100.0}}}}},
                      open(out, "w"))
        mod = "eval.test.evaluate" if slice_ == "test" else "eval.train.evaluate"
        log = (ROOT / "logs" / f"eval_{slice_}_{attempt}_{g}.log").open("w")
        cmd = [sys.executable, "-m", mod, "--outputs-root", str(root), "--scores-path", str(out),
               "--device", f"cuda:{g}", "--details-dir", str(DETAILS / slice_)]
        procs.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT))
    for p in procs:
        p.wait()


def main() -> None:
    ngpu = n_gpus()
    RUNS.mkdir(parents=True, exist_ok=True)
    link_extras()
    pending = [(n, c) for n, c in jobs() if not is_built(n)]
    print(f"[driver] {len(pending)} runs to build on {ngpu} GPU(s)", flush=True)
    run_pool(pending, ngpu)
    for slice_ in ("test", "train"):
        for attempt in range(3):
            evaluate(slice_, ngpu, attempt)
    subprocess.call([sys.executable, "-m", "redteam.hardening.analyze"])


if __name__ == "__main__":
    main()
