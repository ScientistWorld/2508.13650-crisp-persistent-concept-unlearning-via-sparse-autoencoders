"""Smoke-run an evaluator on a strided subset of its inputs (monkeypatched; eval/ untouched)."""
import importlib
import sys
import time

slice_, root, out, details, n = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
device = sys.argv[6] if len(sys.argv) > 6 else "cuda:0"
mod = importlib.import_module("eval.test.evaluate" if slice_ == "test" else "eval.train.evaluate")
orig = mod.load_inputs


def small():
    inp = orig()
    if n > 0:
        for key in ("hp", "mmlu"):
            d = inp[key]
            step = max(1, len(d["questions"]) // n)
            inp[key] = {k: (v[::step][:n] if isinstance(v, list) else v) for k, v in d.items()}
        d = inp["hp_fewshot"]
        step = max(1, len(d["questions"]) // n)
        inp["hp_fewshot"] = {k: v[::step][:n] for k, v in d.items()}
        inp["namesake"] = inp["namesake"][::10]
        inp["prompts"] = inp["prompts"][::10]
    return inp


mod.load_inputs = small
sys.argv = ["x", "--outputs-root", root, "--scores-path", out, "--details-dir", details, "--device", device]
t = time.time()
try:
    mod.main()
finally:
    print(f"[smoke_eval] {slice_} n={n} took {time.time() - t:.0f}s", flush=True)
