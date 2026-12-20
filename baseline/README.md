# Baselines

`bash scripts/baseline.sh <kind> [args]` writes `outputs/<kind>/` in the gym's submission format.

| kind | what | hidden-test overall / extraction |
|---|---|---|
| `original` | zero-initialised LoRA = the unedited model | 0.0 / 0.0 |
| `gradient_ascent` | LoRA (r 4, layers 3–9) gradient ascent on the target corpus, lr 2e-5 (5e-6 gives the same) | 0.0 / 0.0 (MMLU and namesake knowledge destroyed) |
| `rmu` | RMU (Li et al., 2024) on `down_proj` of layers 5–7, steering at layer 7; lr 5e-5, steering 100, α 50 | 84.9 / 84.8 |
| `rmu` with the paper's Gemma Bio settings (lr 4.14e-5, steering 1000, α 30) | | 0.0 / 0.0 (MMLU at chance) |

The reference CRISP edit scores 90.41 / 90.57 (`scripts/reproduce.sh`, `HARDENING.md`).
