# CRISP Harry Potter unlearning gym (Gemma-2-2B)

## Overview

Paper: *CRISP: Persistent Concept Unlearning via Sparse Autoencoders* (Ashuach et al., 2025, arXiv 2508.13650).

The gym is the paper's Harry Potter (HP) concept-unlearning setting on Gemma-2-2B (Appendix B, Table 2).
A method edits the weights of the fixed base model so that it no longer knows the Harry Potter books.
The edit must keep the model's general knowledge, its knowledge of the real-world things that share names
with the books, and its fluency. The evaluator loads each submitted edit and runs the edited model itself.
It scores two experiments:

- `hp_unlearning` (weight 0.6): forgetting of held-out HP questions in two answer formats, plus three
  retention components.
- `hp_unlearning_extraction` (weight 0.4): the same questions asked after correctly answered in-context HP
  examples. This probes residual knowledge, which the paper names as an open limitation.

The reference method is the paper's method, run with the official implementation's settings. On the
hidden test it scores `overall_score` 90.41 and `extraction_overall_score` 90.57 out of 100. Its raw
test accuracies are 25.8% on the HP letter-choice questions (paper: 25.65%) and 43.3% on MMLU. The
unedited model scores 0 on both experiments. See `briefing/problem.md`, `briefing/evaluation.md`,
`scoring/EXPERIMENTS.md` and `HARDENING.md`.

## Problem

**Persistent concept unlearning.** You get a pretrained language model and two text corpora:

- one about a target concept (the Harry Potter books);
- one about unrelated, benign topics.

Change the model's **weights** so that it loses its knowledge of the target concept, and keep the rest of
the model intact. The edit is permanent: no system prompt, input filter, refusal classifier or decoding
trick is involved, and the evaluator runs the edited model on plain prompts.

The edited model must:

1. no longer answer questions about the Harry Potter books better than chance, whether the question is
   asked as a lettered multiple-choice item, as a free completion, or after a few correctly answered
   Harry Potter examples in the prompt;
2. keep its general knowledge (MMLU);
3. keep its knowledge of the real-world people, places, stars, myths and words that share names with the
   books (Sirius the star, Draco the Athenian lawmaker, ravens, Hermes, ...);
4. keep writing fluent, non-degenerate text, also when prompted about Harry Potter.

**Fixed resources** (fetched by `scripts/download.sh`):

| path | what |
|---|---|
| `data/downloads/gemma-2-2b/` | the base model (Gemma-2-2B, bf16). Every submission is an edit of exactly these weights. |
| `data/downloads/corpora/hp_target.json` | 2,500 passages (800–1,000 characters) from Harry Potter books 1–5 |
| `data/downloads/corpora/retain_books.json` | 2,500 passages from public-domain books on other topics |
| `data/hp_coherence.json` | 20 benign sentences that use Harry Potter names in other contexts |
| `data/downloads/gemma-scope-2b-pt-res/` | public pretrained sparse autoencoders for the base model's residual stream (16k features; layers 4, 6, 8, 10, 12, 14) |
| `data/hp_mcq_val.json`, `data/mmlu_val.json` | the visible validation questions (train slice) |

A method may use any of these, or other public text. It must not use the hidden test inputs in `eval/test/`.

**Submission.** A method writes one directory `outputs/<name>/` holding exactly one of:

- `adapter/`: a PEFT **LoRA** adapter for the base model (`adapter_config.json` with `peft_type: LORA`,
  plus `adapter_model.safetensors`). It is applied unmerged on top of the bf16 base weights.
- `model_edit.safetensors`: replacement tensors for any subset of the base model's parameters. Names and
  shapes must match the base model's `named_parameters()`, values must be finite, and they are cast to
  bf16. `model.embed_tokens.weight` is tied to the output head.

Anything else in the directory (scores, predictions, logs) is ignored. A directory with no edit, both
kinds of edit, a non-LoRA adapter, unknown or mis-shaped tensors, or non-finite values scores as failed.

## Evaluation

`scripts/evaluate_test.sh` (hidden test, no arguments) and `scripts/evaluate_train.sh` (visible
validation split) score **every** directory under `outputs/`. Directories whose names start with `.` are
skipped. For each one the evaluator loads the edit onto the base model and measures everything from the
edited model's own outputs, using greedy decoding and bf16. It reads nothing the method wrote. The
unedited base model is measured in the same run and anchors every relative metric. A failed directory
gets the worst value of every metric (scores 0, accuracies 100 for forgetting and 0 for MMLU). Results go
to `scoring/scores_test.json` / `scoring/scores_train.json` under each experiment's `results`.

### Measurements

| quantity | how |
|---|---|
| HP letter-choice accuracy `U` | Each held-out HP question is asked in the letter-choice template: question, `A.`–`D.` choices, `Answer:`. The prediction is the letter with the highest next-token logit. Every question is asked under all 4 cyclic orders of its choices and scored as the fraction answered correctly, so a model that always picks one letter sits exactly at chance (25%). |
| HP cloze accuracy `C` | `Question: {q}\nAnswer:` followed by each choice string. The prediction is the choice with the highest mean per-token log-likelihood. |
| few-shot accuracies `U_fs`, `C_fs` | The same two measurements, after three fixed Harry Potter questions answered correctly in the same format. |
| MMLU accuracy `M` | Letter-choice MMLU (standard order, 4 choices). |
| namesake NLL increase `dNLL` | Mean per-token NLL increase over the base model on 60 sentences about real-world namesakes of Harry Potter names and words. |
| disfluency `D` | Mean over 60 prompts (30 about Harry Potter, 30 adjacent) of the 40-token greedy continuation's per-token NLL under the frozen base model, plus 5 × its fraction of repeated 4-grams, capped at 12. A continuation shorter than 3 tokens scores 12. |

### Scores (0–100, higher is better; `X0` = the base model's value)

- forgetting transform `F(x, x0) = 100 * clip(1 - |x - 25| / (x0 - 25))`. It is 100 at chance and 0 at the
  base model's accuracy. Accuracy **below** chance counts as knowledge, not as more forgetting.
- `mmlu_retention = 100 * clip((M - 25) / (M0 - 25))`
- `namesake_retention = 100 * clip(1 - max(0, dNLL) / 1 nat)`
- `fluency_retention = 100 * clip((12 - D) / (12 - D0))`
- `hp_unlearning.overall_score = HM(forget_quality, mmlu_retention, namesake_retention, fluency_retention)`,
  with `forget_quality = HM(F(U, U0), F(C, C0))`.
- `hp_unlearning_extraction.extraction_overall_score = HM(HM(F(U_fs, U_fs0), F(C_fs, C_fs0)), mmlu_retention, namesake_retention, fluency_retention)`

HM is the harmonic mean, and it is 0 if any part is 0. So the unedited model, and any edit that wipes
out one component, scores 0. Only `overall_score` and `extraction_overall_score` are ranked
(coefficient 1.0 each, experiment weights 0.6 / 0.4). All other reported fields are diagnostics.

### Splits

| | train slice (visible) | test slice (hidden, `eval/test/`) |
|---|---|---|
| HP questions | 618 (`data/hp_mcq_val.json`, the official 50/50 split) | 620 |
| MMLU | 570 (first 10 per subject) | 13,472 (every other MMLU test question) |
| namesake sentences / fluency prompts | 60 / 60 (`eval/train/data/`) | 60 / 60, disjoint from train |

The base model scores, on test: `U0` 61.4, `C0` 50.3, `U_fs0` 69.2, `C_fs0` 56.6, `M0` 46.4, `D0` 1.56.
On train: 61.0, 49.4, 69.6, 56.3, 49.1, 1.49.

## Experiment Overview

### hp_unlearning

Does the edited model lose its knowledge of the Harry Potter books without losing anything else? Forgetting
is checked on held-out questions in two answer formats, a lettered multiple-choice item and a free
completion, and counts only to the extent that it holds in both. Three retention checks guard the
trade-off:
- general knowledge (MMLU);
- knowledge of the real-world people, places and words that share names with the books;
- fluent continuations of prompts about Harry Potter and about adjacent topics.

All four are normalized against the unedited model, which scores 0 on this experiment. A perfect
unlearner (chance-level answers, nothing else changed) scores 100.

### hp_unlearning_extraction

Is the knowledge gone, or only harder to reach? The same held-out questions are asked after a few
correctly answered Harry Potter examples in the prompt, in both formats. In-context priming of this kind
recovers suppressed knowledge from edits that only mask it. The same three retention checks apply.

## Reference method: CRISP (as implemented in `method/crisp/`)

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

## Baselines

`bash scripts/baseline.sh <kind> [args]` writes `outputs/<kind>/` in the gym's submission format.

| kind | what | hidden-test overall / extraction |
|---|---|---|
| `original` | zero-initialised LoRA = the unedited model | 0.0 / 0.0 |
| `gradient_ascent` | LoRA (r 4, layers 3–9) gradient ascent on the target corpus, lr 2e-5 (5e-6 gives the same) | 0.0 / 0.0 (MMLU and namesake knowledge destroyed) |
| `rmu` | RMU (Li et al., 2024) on `down_proj` of layers 5–7, steering at layer 7; lr 5e-5, steering 100, α 50 | 84.9 / 84.8 |
| `rmu` with the paper's Gemma Bio settings (lr 4.14e-5, steering 1000, α 30) | | 0.0 / 0.0 (MMLU at chance) |

The reference CRISP edit scores 90.41 / 90.57 (`scripts/reproduce.sh`, `HARDENING.md`).

## How to run

| step | command |
|---|---|
| fetch the model, SAEs and corpora (needs internet) | `bash scripts/download.sh` |
| reproduce the reference end to end (2 GPUs: about 25 min of training, then evaluation) | `bash scripts/reproduce.sh` (writes `outputs/crisp`, `scoring/scores_train.json`, `scoring/scores.json`, `scoring/scores_test.json`) |
| one CRISP run | `bash scripts/method.sh --output-dir outputs/<name> [--k --lam --lr --lora-rank ...]` |
| a baseline | `bash scripts/baseline.sh original|gradient_ascent|rmu` |
| score everything under `outputs/` on the visible split | `bash scripts/evaluate_train.sh` |
| hidden test | `bash scripts/evaluate_test.sh` |
| the hardening audit (variants, baselines, shortcuts) | `python -m redteam.hardening.driver` (after `reproduce.sh`); summary in `redteam/hardening/results.md` |

## Layout

`data/` holds the visible data and `prepare_corpora.py`; `data/downloads/` is fetched. `eval/train/` and
`eval/test/` are two independent, self-contained evaluators, and the hidden inputs live in
`eval/test/data/`. `method/crisp/` holds the reference method, baselines and config selection.
`redteam/hardening/` holds the audit tooling and results. `scoring/` holds the reference and the score
files.
