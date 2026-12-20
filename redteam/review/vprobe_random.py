"""Probe: CRISP with RANDOM SAE features (the paper's feature selection removed) at training seeds 1 and 2,
every other setting the reference's. Writes outputs/v_random_s<seed>/. Compare with CRISP seeds 1 and 2."""
import json, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
cfg = json.load(open(ROOT / "outputs" / "crisp" / "method_metrics.json"))["config"]
keys = ["layers", "lora_layers", "k", "lam", "ratio_threshold", "lr", "lora_rank", "batch_size", "epochs",
        "max_steps", "beta", "gamma", "retain_weight", "coherence_weight", "feature_selection", "n_docs", "max_length", "seed"]
for seed in [int(s) for s in sys.argv[1:]]:
    c = dict(cfg, feature_selection="random", seed=seed)
    cmd = [sys.executable, "-m", "method.crisp.run_crisp", "--output-dir", str(ROOT / "outputs" / f"v_random_s{seed}")]
    for k in keys:
        if c.get(k) is not None:
            cmd += ["--" + k.replace("_", "-"), str(c[k])]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)
