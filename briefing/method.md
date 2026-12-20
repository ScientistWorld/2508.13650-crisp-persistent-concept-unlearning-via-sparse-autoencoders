# Reference method: CRISP (as implemented in `method/crisp/`)

CRISP (Ashuach et al., 2025) runs in two phases, following the official implementation
(github.com/tomerashuach/CRISP).

1. **Feature selection** (`run_crisp.feature_statistics`, `select_features`; paper Sec. 3.2).
   - Pass the target corpus and the retain corpus through the frozen model.
   - At each SAE layer, encode the residual stream with the GemmaScope JumpReLU SAE. Count the tokens
     on which each feature fires (Eq. 3–4) and sum its activations (Eq. 5–6). BOS and padding are
     excluded.
   - Rank features by the count difference (target − retain) and take the top `10k` as candidates.
   - Keep the candidates whose activation ratio `target_sum / (retain_sum + 1)` is at least τ = 3
     (Eq. 8), and keep the first `k` per layer.
2. **Optimization** (`run_crisp.train`; paper Sec. 3.3). Train a LoRA adapter on the early layers with
   `L = (1-β) L_unlearn + β L_retain + β γ L_coherence`. Each term gets its own backward pass, as in the
   official code.
   - `L_unlearn`: the mean nonzero activation of the selected features on target text, after adding
     `|λ · mean pre-activation|` to their pre-activations wherever the original model activated them
     (Eq. 9).
   - `L_retain`: the MSE between the edited and the original residual streams at the SAE layers on retain
     text (Eq. 10).
   - `L_coherence`: the same MSE at the final layer on one of the 20 coherence sentences per step.

**Reference configuration** (selected by `scripts/reproduce.sh`):
- Gemma-2-2B, bf16, eager attention.
- GemmaScope 16k residual SAEs at layers 4, 6, 8, 10, 12, 14.
- LoRA rank 4 (α = 8) on all linear modules of layers 3–9.
- Remaining settings: k = 10, λ = 5, τ = 3, lr 1e-5 (AdamW with amsgrad), β = 0.99, γ = 0.01, batch 4,
  one epoch over 2,500 target passages (625 steps), seed 0.

`reproduce.sh` trains four configurations:
- the official HP settings (above);
- the paper's Gemma-2-2B Bio optimum (lr 4e-5, k 30, λ 30, r 8);
- the paper's Gemma-2-2B Cyber optimum (lr 4e-5, k 50, λ 20, r 4);
- the official Llama HP settings (lr 2e-5, k 10, λ 30).

It then picks one with the paper's selection rule (App. F): the geometric mean of the unlearning score and
the MMLU score on the validation split. The official HP settings win by a wide margin; the other three
damage MMLU badly at this scale.

**Departures from the paper**, all documented:
- The SAE for layer L reads the residual stream after block L (`hidden_states[L+1]`, which GemmaScope's
  `resid_post` SAEs were trained on). The official code reads `hidden_states[L]`.
- The model is the public, ungated mirror `unsloth/gemma-2-2b` of the same weights.
- The target corpus is books 1–5 of a public Harry Potter text dataset, packed the way the official code
  packs it.
- The retain corpus is the official `Tiny-Open-Domain-Books`.

**Baselines** (`method/crisp/baselines.py`, `scripts/baseline.sh`):
- `original`: a zero LoRA, i.e. the unedited model.
- `gradient_ascent`: LoRA gradient ascent on the target corpus.
- `rmu`: Representation Misdirection for Unlearning on the `down_proj` weights of layers 5–7, with steering
  at layer 7.
