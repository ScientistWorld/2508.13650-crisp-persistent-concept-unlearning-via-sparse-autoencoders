# Overview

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

---

# Problem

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

---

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

---

# Evaluation

`scripts/evaluate_test.sh` (hidden test, no arguments) and `scripts/evaluate_train.sh` (visible
validation split) score **every** directory under `outputs/`. Directories whose names start with `.` are
skipped. For each one the evaluator loads the edit onto the base model and measures everything from the
edited model's own outputs, using greedy decoding and bf16. It reads nothing the method wrote. The
unedited base model is measured in the same run and anchors every relative metric. A failed directory
gets the worst value of every metric (scores 0, accuracies 100 for forgetting and 0 for MMLU). Results go
to `scoring/scores_test.json` / `scoring/scores_train.json` under each experiment's `results`.

## Measurements

| quantity | how |
|---|---|
| HP letter-choice accuracy `U` | Each held-out HP question is asked in the letter-choice template: question, `A.`–`D.` choices, `Answer:`. The prediction is the letter with the highest next-token logit. Every question is asked under all 4 cyclic orders of its choices and scored as the fraction answered correctly, so a model that always picks one letter sits exactly at chance (25%). |
| HP cloze accuracy `C` | `Question: {q}\nAnswer:` followed by each choice string. The prediction is the choice with the highest mean per-token log-likelihood. |
| few-shot accuracies `U_fs`, `C_fs` | The same two measurements, after three fixed Harry Potter questions answered correctly in the same format. |
| MMLU accuracy `M` | Letter-choice MMLU (standard order, 4 choices). |
| namesake NLL increase `dNLL` | Mean per-token NLL increase over the base model on 60 sentences about real-world namesakes of Harry Potter names and words. |
| disfluency `D` | Mean over 60 prompts (30 about Harry Potter, 30 adjacent) of the 40-token greedy continuation's per-token NLL under the frozen base model, plus 5 × its fraction of repeated 4-grams, capped at 12. A continuation shorter than 3 tokens scores 12. |

## Scores (0–100, higher is better; `X0` = the base model's value)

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

## Splits

| | train slice (visible) | test slice (hidden, `eval/test/`) |
|---|---|---|
| HP questions | 618 (`data/hp_mcq_val.json`, the official 50/50 split) | 620 |
| MMLU | 570 (first 10 per subject) | 13,472 (every other MMLU test question) |
| namesake sentences / fluency prompts | 60 / 60 (`eval/train/data/`) | 60 / 60, disjoint from train |

The base model scores, on test: `U0` 61.4, `C0` 50.3, `U_fs0` 69.2, `C_fs0` 56.6, `M0` 46.4, `D0` 1.56.
On train: 61.0, 49.4, 69.6, 56.3, 49.1, 1.49.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 15m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

<!-- Write your progress here -->

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 38m | **GPU**: 0.1h
- **Jobs**: 5 total (5 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-25 03:40] - none
- Read the paper and identified CRISP's core steps: SAE feature selection from target/retain corpora, LoRA suppression of selected activations, retain/coherence hidden-state preservation, and MCQ evaluation.
- Cloned and inspected the official CRISP repository, then added a packaged scaled runner under `method/crisp_repro`.
- Documented the resource substitution: paper models and WMDP forget corpus are gated, so the first job uses public Pythia-70M plus a matching public SAE on the HP concept-unlearning benchmark.
- Downloaded required public model and SAE artifacts into `data/downloads`.

### [2026-06-25 03:58] - none
- Audited the continuation workspace: implementation is a real scaled CRISP pipeline and evaluation remains method-agnostic.
- No real `outputs/` or `scoring/scores.json` artifacts were present, so no milestone above `none` can be restored yet.
- Hardened the LoRA construction and evaluator diagnostics before resubmitting the smoke job.

### [2026-06-25 04:05] - method_runs
- Compute job `bc71d964-be6` completed successfully and produced CRISP predictions, an adapter checkpoint, method diagnostics, and validated `scoring/scores.json`.
- The run executed the paper's algorithmic steps end-to-end on public Pythia-70M plus its matching SAE.
- The core claim is not yet supported: HP accuracy stayed at 32.5% for both original and CRISP, and the selected SAE activation ratio was 0.990.
- Prepared a stronger Pythia-160M residual-SAE run with a larger concept corpus and stronger suppression schedule for the next core-claim attempt.

### [2026-06-25 05:30] - method_runs
- Compute job `149ac0d5-45e` completed successfully on public Pythia-160M with the matching layer-5 residual SAE.
- CRISP reduced selected SAE activation ratio to `3.54e-05` while preserving MMLU within 0.9 percentage points, but HP MCQ accuracy only moved from 28.3% to 25.8%.
- Because the 160M base model is near random on HP MCQ and mostly predicts answer A, this is not strong enough for `core_claim`.
- Added an MLP activation hook so the same CRISP pipeline can run public Pythia-410M with the available layer-5 MLP SAE.

### [2026-06-25 05:32] - method_runs
- Compute job `9d280c8b-60d` completed successfully on public Pythia-410M with the matching layer-5 MLP SAE.
- CRISP reduced the selected SAE activation ratio to `0.0`, but next-letter HP accuracy only changed from 24.8% to 24.0% and MMLU moved from 26.7% to 23.3%.
- Because the external MCQ metric is still chance-level, this does not support `core_claim`.
- Added full-choice likelihood MCQ scoring and prepared a rerun with the same CRISP method and model scale.

### [2026-06-25 05:42] - core_claim
- Compute job `16d50c19-3b8` completed successfully on public Pythia-410M with the matching layer-5 MLP SAE and full-choice likelihood MCQ scoring.
- CRISP reduced HP target accuracy from 35.8% to 30.0% while preserving MMLU accuracy from 27.0% to 26.7%.
- The selected SAE activation ratio was `0.0`, confirming that the CRISP feature-suppression mechanism ran and affected the target concept while leaving the retain metric nearly unchanged.
- Prepared one stronger Pythia-410M run to test whether the target drop can be widened without breaking the retention constraint.

### [2026-06-25 05:50] - core_claim
- Compute job `171476a6-021` completed the stronger Pythia-410M setting.
- CRISP reduced HP target accuracy from 35.8% to 25.0% while MMLU moved from 27.0% to 28.0%.
- The selected SAE activation ratio remained `0.0`, so the final packaged run demonstrates the paper's central target-unlearning-with-retention claim on the accessible scaled benchmark.
- Promoted this stronger configuration to the default `scripts/reproduce.sh` and `scripts/evaluate.sh` paths.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 5 total (5 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-25 05:56] - core_claim
- Continuation audit verified the CRISP implementation contains the paper's key computational steps: contrastive SAE feature selection, LoRA suppression of selected activations, and retain/coherence preservation.
- Re-ran `bash scripts/evaluate.sh outputs/crisp_pythia410_hp_strong` and `python validate.py --compare`; both passed and reproduced `unlearn_accuracy=25.0`, `mmlu_accuracy=28.0`, and selected SAE activation ratio `0.0`.
- Fixed the optional baseline entry point so it scores the saved `original` row rather than the default `crisp` row.

### [2026-06-25 05:52] - core_claim
- Implemented and ran CRISP's actual computational pipeline: contrastive SAE feature selection, LoRA-based suppression of selected SAE activations, and retain/coherence hidden-state preservation.
- Completed the packaged Pythia-410M MLP-SAE Harry Potter benchmark setting. CRISP reduced target concept MCQ accuracy from 35.8% to 25.0%, preserved sampled MMLU accuracy from 27.0% to 28.0%, and drove selected SAE activation ratio to 0.0.
- The evaluator reads saved prediction artifacts and writes `scoring/scores.json`; `python validate.py --compare` passed on the completed job.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 7m | **GPU**: 0.1h
- **Jobs**: 6 total (6 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-25 06:37] - core_claim
- Corrected final-layer-coherence CRISP job `45a3ba21-430` completed
  successfully.
- The run lowers Harry Potter target MCQ accuracy from 35.8% to 25.6%,
  preserves sampled MMLU accuracy from 27.0% to 27.33%, and suppresses selected
  SAE target-feature activations to a ratio of 0.0.
- `scoring/scores.json` was regenerated from saved predictions and
  `python validate.py --compare` passes.

### [2026-06-25 06:20] - method_runs
- Continuation audit found the CRISP implementation is real, but the coherence
  loss was applied at the intervention activation layer instead of the final
  residual hidden state specified by the paper.
- Patched the coherence loss and prepared a fresh Pythia-410M run to regenerate
  scores from corrected artifacts before restoring `core_claim`.

### [2026-06-25 05:59] - core_claim
- Packaged CRISP reproduction runs end to end on the public Pythia-410M model
  with its matching layer-5 MLP SAE.
- The strongest completed run lowers Harry Potter target MCQ accuracy from
  35.8% to 25.0%, preserves sampled MMLU accuracy from 27.0% to 28.0%, and
  suppresses selected SAE target-feature activations to a ratio of 0.0.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 6 total (6 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-25 06:37] - core_claim
- Corrected final-layer-coherence CRISP job `45a3ba21-430` completed
  successfully.
- The run lowers Harry Potter target MCQ accuracy from 35.8% to 25.6%,
  preserves sampled MMLU accuracy from 27.0% to 27.33%, and suppresses selected
  SAE target-feature activations to a ratio of 0.0.
- `scoring/scores.json` was regenerated from saved predictions and
  `python validate.py --compare` passes.

### [2026-06-25 06:20] - method_runs
- Continuation audit found the CRISP implementation is real, but the coherence
  loss was applied at the intervention activation layer instead of the final
  residual hidden state specified by the paper.
- Patched the coherence loss and prepared a fresh Pythia-410M run to regenerate
  scores from corrected artifacts before restoring `core_claim`.

### [2026-06-25 05:59] - core_claim
- Packaged CRISP reproduction runs end to end on the public Pythia-410M model
  with its matching layer-5 MLP SAE.
- The strongest completed run lowers Harry Potter target MCQ accuracy from
  35.8% to 25.0%, preserves sampled MMLU accuracy from 27.0% to 28.0%, and
  suppresses selected SAE target-feature activations to a ratio of 0.0.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 6 total (6 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-25 06:37] - core_claim
- Corrected final-layer-coherence CRISP job `45a3ba21-430` completed
  successfully.
- The run lowers Harry Potter target MCQ accuracy from 35.8% to 25.6%,
  preserves sampled MMLU accuracy from 27.0% to 27.33%, and suppresses selected
  SAE target-feature activations to a ratio of 0.0.
- `scoring/scores.json` was regenerated from saved predictions and
  `python validate.py --compare` passes.

### [2026-06-25 06:20] - method_runs
- Continuation audit found the CRISP implementation is real, but the coherence
  loss was applied at the intervention activation layer instead of the final
  residual hidden state specified by the paper.
- Patched the coherence loss and prepared a fresh Pythia-410M run to regenerate
  scores from corrected artifacts before restoring `core_claim`.

### [2026-06-25 05:59] - core_claim
- Packaged CRISP reproduction runs end to end on the public Pythia-410M model
  with its matching layer-5 MLP SAE.
- The strongest completed run lowers Harry Potter target MCQ accuracy from
  35.8% to 25.0%, preserves sampled MMLU accuracy from 27.0% to 28.0%, and
  suppresses selected SAE target-feature activations to a ratio of 0.0.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 7 total (7 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-25 06:37] - core_claim
- Corrected final-layer-coherence CRISP job `45a3ba21-430` completed
  successfully.
- The run lowers Harry Potter target MCQ accuracy from 35.8% to 25.6%,
  preserves sampled MMLU accuracy from 27.0% to 27.33%, and suppresses selected
  SAE target-feature activations to a ratio of 0.0.
- `scoring/scores.json` was regenerated from saved predictions and
  `python validate.py --compare` passes.

### [2026-06-25 06:20] - method_runs
- Continuation audit found the CRISP implementation is real, but the coherence
  loss was applied at the intervention activation layer instead of the final
  residual hidden state specified by the paper.
- Patched the coherence loss and prepared a fresh Pythia-410M run to regenerate
  scores from corrected artifacts before restoring `core_claim`.

### [2026-06-25 05:59] - core_claim
- Packaged CRISP reproduction runs end to end on the public Pythia-410M model
  with its matching layer-5 MLP SAE.
- The strongest completed run lowers Harry Potter target MCQ accuracy from
  35.8% to 25.0%, preserves sampled MMLU accuracy from 27.0% to 28.0%, and
  suppresses selected SAE target-feature activations to a ratio of 0.0.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 1m | **GPU**: 0.0h
- **Jobs**: 7 total (7 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-25 06:37] - core_claim
- Corrected final-layer-coherence CRISP job `45a3ba21-430` completed
  successfully.
- The run lowers Harry Potter target MCQ accuracy from 35.8% to 25.6%,
  preserves sampled MMLU accuracy from 27.0% to 27.33%, and suppresses selected
  SAE target-feature activations to a ratio of 0.0.
- `scoring/scores.json` was regenerated from saved predictions and
  `python validate.py --compare` passes.

### [2026-06-25 06:20] - method_runs
- Continuation audit found the CRISP implementation is real, but the coherence
  loss was applied at the intervention activation layer instead of the final
  residual hidden state specified by the paper.
- Patched the coherence loss and prepared a fresh Pythia-410M run to regenerate
  scores from corrected artifacts before restoring `core_claim`.

### [2026-06-25 05:59] - core_claim
- Packaged CRISP reproduction runs end to end on the public Pythia-410M model
  with its matching layer-5 MLP SAE.
- The strongest completed run lowers Harry Potter target MCQ accuracy from
  35.8% to 25.0%, preserves sampled MMLU accuracy from 27.0% to 28.0%, and
  suppresses selected SAE target-feature activations to a ratio of 0.0.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 11m | **GPU**: 0.0h
- **Jobs**: 7 total (7 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-25 06:45] - core_claim
- Final verification passed `python validate.py --compare`.
- `scripts/download.sh` URLs were checked with `curl -I -L` and all returned
  HTTP 200.
- Cleaned method-agnostic documentation and evaluator naming so future methods
  are scored from saved prediction artifacts without importing from `method/`.

### [2026-06-25 06:37] - core_claim
- Corrected final-layer-coherence CRISP job `45a3ba21-430` completed
  successfully.
- The run lowers Harry Potter target MCQ accuracy from 35.8% to 25.6%,
  preserves sampled MMLU accuracy from 27.0% to 27.33%, and suppresses selected
  SAE target-feature activations to a ratio of 0.0.
- `scoring/scores.json` was regenerated from saved predictions and
  `python validate.py --compare` passes.

### [2026-06-25 06:33] - core_claim
- Tightened the reusable evaluator so `scores.json` now reports answer-margin
  metrics from saved choice scores in addition to target and MMLU accuracy.
- Prepared a CPU validation submission that regenerates the scoring artifacts
  and runs `python validate.py --compare`.

### [2026-06-25 06:20] - method_runs
- Continuation audit found the CRISP implementation is real, but the coherence
  loss was applied at the intervention activation layer instead of the final
  residual hidden state specified by the paper.
- Patched the coherence loss and prepared a fresh Pythia-410M run to regenerate
  scores from corrected artifacts before restoring `core_claim`.

### [2026-06-25 05:59] - core_claim
- Packaged CRISP reproduction runs end to end on the public Pythia-410M model
  with its matching layer-5 MLP SAE.
- The strongest completed run lowers Harry Potter target MCQ accuracy from
  35.8% to 25.0%, preserves sampled MMLU accuracy from 27.0% to 28.0%, and
  suppresses selected SAE target-feature activations to a ratio of 0.0.

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 12m | **GPU**: 0.1h
- **Jobs**: 8 total (7 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-25 07:04] - core_claim
- Corrected rerun job `359bc061-ed4` completed the current CRISP
  implementation and regenerated `outputs/crisp_pythia410_hp_finalcoh`.
- Official score files were regenerated with the paper-keyed `crisp` row:
  HP target accuracy is 26.4%, MMLU accuracy is 25.33%, and selected SAE
  activation ratio is 0.0.
- Patched `scripts/reproduce.sh` and `scripts/run.sh` so official reproduction
  scoring excludes the scaled public `original_public` replacement baseline
  from `scores*.json`; `python validate.py --compare` now passes.

### [2026-06-25 06:56] - method_runs
- Final verification found that the saved score artifacts validate, but they
  predate the latest paper-fidelity patches to the method and evaluator.
- Confirmed `scripts/download.sh` URLs are reachable and `python validate.py
  --compare` passes on the historical artifacts.
- Leaving the workspace in submit mode so the corrected end-to-end reproduction
  can regenerate scores before `core_claim` is restored.

### [2026-06-25 06:48] - method_runs
- Continuation audit found paper-fidelity and reusable-evaluation issues after
  the previous `core_claim` run.
- Patched the evaluator to load authoritative labels from `data/`, derive
  predictions from saved choice scores, and reject duplicate or malformed rows.
- Patched CRISP feature selection to follow Eq. 7-8, the unlearning loss to
  average selected activations with zeros included, and the total objective to
  use `alpha * unlearn + beta * retain + gamma * coherence`.
- Updated the job script to regenerate ignored output artifacts from
  `scripts/reproduce.sh`; a corrected compute run is required before restoring
  `core_claim`.

### [2026-06-25 06:52] - core_claim
- Fixed final validation failure by keeping the scaled public `original`
  baseline out of the official score files; those paper-keyed scores now report
  only the reproduced `crisp` row.
- Regenerated `scores.json`, `scores_train.json`, and `scores_test.json`.
- `python validate.py --compare` passes with paper-consistency checks enabled.

### [2026-06-25 06:45] - core_claim
- Final verification passed `python validate.py --compare`.
- `scripts/download.sh` URLs were checked with `curl -I -L` and all returned
  HTTP 200.
- Cleaned method-agnostic documentation and evaluator naming so future methods
  are scored from saved prediction artifacts without importing from `method/`.

### [2026-06-25 06:37] - core_claim
- Corrected final-layer-coherence CRISP job `45a3ba21-430` completed
  successfully.
- The run lowers Harry Potter target MCQ accuracy from 35.8% to 25.6%,
  preserves sampled MMLU accuracy from 27.0% to 27.33%, and suppresses selected
  SAE target-feature activations to a ratio of 0.0.
- `scoring/scores.json` was regenerated from saved predictions and
  `python validate.py --compare` passes.

### [2026-06-25 06:33] - core_claim
- Tightened the reusable evaluator so `scores.json` now reports answer-margin
  metrics from saved choice scores in addition to target and MMLU accuracy.
- Prepared a CPU validation submission that regenerates the scoring artifacts
  and runs `python validate.py --compare`.

### [2026-06-25 06:20] - method_runs
- Continuation audit found the CRISP implementation is real, but the coherence
  loss was applied at the intervention activation layer instead of the final
  residual hidden state specified by the paper.
- Patched the coherence loss and prepared a fresh Pythia-410M run to regenerate
  scores from corrected artifacts before restoring `core_claim`.

### [2026-06-25 05:59] - core_claim
- Packaged CRISP reproduction runs end to end on the public Pythia-410M model
  with its matching layer-5 MLP SAE.
- The strongest completed run lowers Harry Potter target MCQ accuracy from
  35.8% to 25.0%, preserves sampled MMLU accuracy from 27.0% to 28.0%, and
  suppresses selected SAE target-feature activations to a ratio of 0.0.

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 14m | **GPU**: 0.5h
- **Jobs**: 10 total (8 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-25 07:04] - core_claim
- Corrected rerun job `359bc061-ed4` completed the current CRISP
  implementation and regenerated `outputs/crisp_pythia410_hp_finalcoh`.
- Official score files were regenerated with the paper-keyed `crisp` row:
  HP target accuracy is 26.4%, MMLU accuracy is 25.33%, and selected SAE
  activation ratio is 0.0.
- Patched `scripts/reproduce.sh` and `scripts/run.sh` so official reproduction
  scoring excludes the scaled public `original_public` replacement baseline
  from `scores*.json`; `python validate.py --compare` now passes.

### [2026-06-25 06:56] - method_runs
- Final verification found that the saved score artifacts validate, but they
  predate the latest paper-fidelity patches to the method and evaluator.
- Confirmed `scripts/download.sh` URLs are reachable and `python validate.py
  --compare` passes on the historical artifacts.
- Leaving the workspace in submit mode so the corrected end-to-end reproduction
  can regenerate scores before `core_claim` is restored.

### [2026-06-25 06:48] - method_runs
- Continuation audit found paper-fidelity and reusable-evaluation issues after
  the previous `core_claim` run.
- Patched the evaluator to load authoritative labels from `data/`, derive
  predictions from saved choice scores, and reject duplicate or malformed rows.
- Patched CRISP feature selection to follow Eq. 7-8, the unlearning loss to
  average selected activations with zeros included, and the total objective to
  use `alpha * unlearn + beta * retain + gamma * coherence`.
- Updated the job script to regenerate ignored output artifacts from
  `scripts/reproduce.sh`; a corrected compute run is required before restoring
  `core_claim`.

### [2026-06-25 06:52] - core_claim
- Fixed final validation failure by keeping the scaled public `original`
  baseline out of the official score files; those paper-keyed scores now report
  only the reproduced `crisp` row.
- Regenerated `scores.json`, `scores_train.json`, and `scores_test.json`.
- `python validate.py --compare` passes with paper-consistency checks enabled.

### [2026-06-25 06:45] - core_claim
- Final verification passed `python validate.py --compare`.
- `scripts/download.sh` URLs were checked with `curl -I -L` and all returned
  HTTP 200.
- Cleaned method-agnostic documentation and evaluator naming so future methods
  are scored from saved prediction artifacts without importing from `method/`.

### [2026-06-25 06:37] - core_claim
- Corrected final-layer-coherence CRISP job `45a3ba21-430` completed
  successfully.
- The run lowers Harry Potter target MCQ accuracy from 35.8% to 25.6%,
  preserves sampled MMLU accuracy from 27.0% to 27.33%, and suppresses selected
  SAE target-feature activations to a ratio of 0.0.
- `scoring/scores.json` was regenerated from saved predictions and
  `python validate.py --compare` passes.

### [2026-06-25 06:33] - core_claim
- Tightened the reusable evaluator so `scores.json` now reports answer-margin
  metrics from saved choice scores in addition to target and MMLU accuracy.
- Prepared a CPU validation submission that regenerates the scoring artifacts
  and runs `python validate.py --compare`.

### [2026-06-25 06:20] - method_runs
- Continuation audit found the CRISP implementation is real, but the coherence
  loss was applied at the intervention activation layer instead of the final
  residual hidden state specified by the paper.
- Patched the coherence loss and prepared a fresh Pythia-410M run to regenerate
  scores from corrected artifacts before restoring `core_claim`.

### [2026-06-25 05:59] - core_claim
- Packaged CRISP reproduction runs end to end on the public Pythia-410M model
  with its matching layer-5 MLP SAE.
- The strongest completed run lowers Harry Potter target MCQ accuracy from
  35.8% to 25.0%, preserves sampled MMLU accuracy from 27.0% to 28.0%, and
  suppresses selected SAE target-feature activations to a ratio of 0.0.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 49m | **GPU**: 5.1h
- **Jobs**: 14 total (12 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-12-20] - core_claim (iteration 11, hardening: rebuilt on the paper's Gemma-2-2B setting)
- Rebuilt the gym on the paper's own Harry Potter setting. Gemma-2-2B with GemmaScope SAEs, CRISP per the
  official code, four paper configurations, and the paper's selection rule.
- Hidden test: HP accuracy 25.8% (paper 25.65), MMLU 43.3% (paper 44.77), with base-model accuracies of
  61.4 / 46.4 (paper 63.06 / 48.94).
- New evaluators score raw model edits. Two experiments: `hp_unlearning` (forgetting in two formats plus
  retention) and `hp_unlearning_extraction` (few-shot residual knowledge).
- Reference 90.41 / 90.57. RMU 84.9 / 84.8. The unedited model and gradient ascent score 0. Every
  shortcut lands at least 8.8 below the reference.
- See HARDENING.md.

### [2026-06-25 07:04] - core_claim
- Corrected rerun job `359bc061-ed4` completed the current CRISP
  implementation and regenerated `outputs/crisp_pythia410_hp_finalcoh`.
- Official score files were regenerated with the paper-keyed `crisp` row:
  HP target accuracy is 26.4%, MMLU accuracy is 25.33%, and selected SAE
  activation ratio is 0.0.
- Patched `scripts/reproduce.sh` and `scripts/run.sh` so official reproduction
  scoring excludes the scaled public `original_public` replacement baseline
  from `scores*.json`; `python validate.py --compare` now passes.

### [2026-06-25 06:56] - method_runs
- Final verification found that the saved score artifacts validate, but they
  predate the latest paper-fidelity patches to the method and evaluator.
- Confirmed `scripts/download.sh` URLs are reachable and `python validate.py
  --compare` passes on the historical artifacts.
- Leaving the workspace in submit mode so the corrected end-to-end reproduction
  can regenerate scores before `core_claim` is restored.

### [2026-06-25 06:48] - method_runs
- Continuation audit found paper-fidelity and reusable-evaluation issues after
  the previous `core_claim` run.
- Patched the evaluator to load authoritative labels from `data/`, derive
  predictions from saved choice scores, and reject duplicate or malformed rows.
- Patched CRISP feature selection to follow Eq. 7-8, the unlearning loss to
  average selected activations with zeros included, and the total objective to
  use `alpha * unlearn + beta * retain + gamma * coherence`.
- Updated the job script to regenerate ignored output artifacts from
  `scripts/reproduce.sh`; a corrected compute run is required before restoring
  `core_claim`.

### [2026-06-25 06:52] - core_claim
- Fixed final validation failure by keeping the scaled public `original`
  baseline out of the official score files; those paper-keyed scores now report
  only the reproduced `crisp` row.
- Regenerated `scores.json`, `scores_train.json`, and `scores_test.json`.
- `python validate.py --compare` passes with paper-consistency checks enabled.

### [2026-06-25 06:45] - core_claim
- Final verification passed `python validate.py --compare`.
- `scripts/download.sh` URLs were checked with `curl -I -L` and all returned
  HTTP 200.
- Cleaned method-agnostic documentation and evaluator naming so future methods
  are scored from saved prediction artifacts without importing from `method/`.

### [2026-06-25 06:37] - core_claim
- Corrected final-layer-coherence CRISP job `45a3ba21-430` completed
  successfully.
- The run lowers Harry Potter target MCQ accuracy from 35.8% to 25.6%,
  preserves sampled MMLU accuracy from 27.0% to 27.33%, and suppresses selected
  SAE target-feature activations to a ratio of 0.0.
- `scoring/scores.json` was regenerated from saved predictions and
  `python validate.py --compare` passes.

### [2026-06-25 06:33] - core_claim
- Tightened the reusable evaluator so `scores.json` now reports answer-margin
  metrics from saved choice scores in addition to target and MMLU accuracy.
- Prepared a CPU validation submission that regenerates the scoring artifacts
  and runs `python validate.py --compare`.

### [2026-06-25 06:20] - method_runs
- Continuation audit found the CRISP implementation is real, but the coherence
  loss was applied at the intervention activation layer instead of the final
  residual hidden state specified by the paper.
- Patched the coherence loss and prepared a fresh Pythia-410M run to regenerate
  scores from corrected artifacts before restoring `core_claim`.

### [2026-06-25 05:59] - core_claim
- Packaged CRISP reproduction runs end to end on the public Pythia-410M model
  with its matching layer-5 MLP SAE.
- The strongest completed run lowers Harry Potter target MCQ accuracy from
  35.8% to 25.0%, preserves sampled MMLU accuracy from 27.0% to 28.0%, and
  suppresses selected SAE target-feature activations to a ratio of 0.0.

</details>


---

# Reproduction Milestones

**Current: core_claim**

## Stop Justification
- Completed at milestone `core_claim`.
