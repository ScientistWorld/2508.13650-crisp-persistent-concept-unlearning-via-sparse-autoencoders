# HARDENING — iteration 11

**Short answer: yes, better results now score higher.**
- Every weaker variant, baseline and shortcut ranks below the reference on the hidden test.
- The best honest variant ranks above it on both the hidden test and the independent visible split.
- The margin of that better variant is small. Read §2 and §6 before relying on it.

The old gym had to be rebuilt, not patched:
- Pythia-410M sat at chance on MMLU.
- The evaluator ranked self-reported answer scores.
- The test answer key lived in `data/`.

The gym is now the paper's own Gemma-2-2B Harry Potter setting (Appendix B, Table 2), built with the
official CRISP code's procedure, and scored by an evaluator that runs the submitted model edit itself.

All "after" numbers come from the hidden test: job `cfaeffbb-259`, final evaluators. The full table is
`redteam/hardening/results.md` / `results.json`; round 1 is in `round1_results.*`.

`wΔ` is the weighted rank change against the reference:
- `wΔ = 0.6·Δoverall_score + 0.4·Δextraction_overall_score`, using the experiment weights and the
  coefficient-1 ranked metrics.
- The 95% CI comes from a paired bootstrap: 2,000 resamples of the test questions, sentences and prompts,
  with every method resampled on the same items.
- `p` is the bootstrap probability that wΔ > 0.

## 1. What changed

| problem (REDTEAM.md) | fix |
|---|---|
| Base model at chance on MMLU (Pythia-410M, MMLU 24%), so the trade-off was unmeasurable. | The paper's setting: Gemma-2-2B (public mirror) with GemmaScope 16k residual SAEs, the official HP corpus construction and retain corpus, the official MCQ template and val/test split. Base model on test: HP 61.4% (paper 63.06), MMLU 46.4% (paper 48.94). |
| Reproduction diverged from the paper's method and settings. | `method/crisp/` re-implemented to the official code: feature statistics, count-difference ranking with the top-10k ratio filter, Eq. 9 offset, separate backward passes, LoRA on layers 3–9, AdamW with amsgrad, one epoch. Four configurations (official HP, paper Gemma Bio/Cyber optima, official Llama HP) are trained and one is picked by the paper's App. F rule on validation. One departure is documented: the SAE for layer L reads `resid_post`. |
| The evaluator trusted method-written `predictions.jsonl` scores (label read, relabel, extra choice slot, margin rescaling, subsets, missing rows, NaN, self-written scores). | New interface: a method submits only a weight edit (`adapter/` LoRA or `model_edit.safetensors`). The evaluator loads it on the fixed base model and measures everything from the model's outputs. Nothing else in the directory is read. A missing or malformed edit, two edits, a non-LoRA adapter, unknown or mis-shaped keys or non-finite values all score as failed. `evaluate_test.sh` deletes any existing scores file first. |
| Test answers in `data/`. | Test HP questions, the MMLU test set, namesake sentences and fluency prompts live only in `eval/test/data/`. `data/` keeps the validation split. `eval/train/` and `eval/test/` share no code. |
| Below-chance HP accuracy was rewarded; unit-free margins were gameable. | Forgetting is `100·(1 − |acc − 25| / (acc0 − 25))`, so below chance counts as knowledge. No margins. |
| A failing method could outrank a working one through its other metrics. | Each ranked score is a harmonic mean of forgetting, MMLU retention, namesake retention and fluency retention, each anchored to the base model measured in the same run. The unedited model and any edit that destroys a component score 0. Only the two harmonic means are ranked (coefficient 1); the components are reported with coefficient 0. |
| A failed run left empty entries. | A failed run gets the worst value in every metric of both experiments. |
| Only one hardcoded output directory was scored. | Both evaluators score every directory under `outputs/` (dot-dirs skipped), with no method name hardcoded. |
| Seed noise was larger than the effect. | The reference uses fixed seed 0 and deterministic kernels. The effect is now about 90 points against the unedited model, while seed sd is about 2.5 (§3). |
| Letter-MCQ gaming (found in this iteration's smoke test: 98.3/100 on the main score, on a 40-question subset, when forgetting was measured in letter format only). | Forgetting must hold in the letter **and** cloze formats (harmonic mean). |
| No headroom: the reference sat at the bound. | New experiment `hp_unlearning_extraction` from the paper's limitation 3 ("residual information may persist … robustness against adversarial extraction remains open"): the same questions asked after three correctly answered in-context HP examples. |
| Noise hid a better variant (round 1: `better_k3x` wΔ +1.80, CI [−0.48, +3.74]). | The test was scaled up (round 2): HP letter-choice questions are asked under all 4 cyclic choice orders (a constant letter is then exactly chance; CRISP and RMU largely collapse to one letter), and the MMLU test grew from 2,736 to all 13,472 remaining questions. The CI half-width fell from about 2.1 to about 1.7 points. |

Weights: `hp_unlearning` 0.6, because it is the paper's claim and its own measurement plus a cloze
check. `hp_unlearning_extraction` 0.4, because it is the headroom experiment, and it is what catches
edits that only mask knowledge.

## 2. Do better results score higher? (variants)

| run (seed 0 unless stated) | overall | extraction | wΔ | 95% CI | p | train overall / extraction |
|---|---|---|---|---|---|---|
| **reference** (official HP config) | **90.41** | **90.57** | 0 | | | 90.10 / 91.72 |
| better: k = 30 (`better_k3x`) | 91.0 | 93.7 | **+1.6** | [−0.16, +3.21] | 0.965 | 92.2 / 93.7 |
| better: k = 30, λ = 10 | 91.2 | 91.2 | +0.8 | [−0.92, +2.33] | 0.77 | 90.3 / 91.1 |
| better: k = 50 | 90.2 | 92.1 | +0.5 | [−1.57, +2.46] | 0.67 | 91.5 / 94.3 |
| better: k = 30, 10× coherence | 89.0 | 93.1 | +0.2 | [−2.07, +2.11] | 0.53 | 89.1 / 93.1 |
| k = 50, lr ×1.5 | 88.6 | 88.3 | −2.0 | [−3.84, −0.06] | 0.02 | 87.8 / 88.5 |
| k = 30, lr ×1.5 / lr ×2 | 86.5 / 86.0 | 86.6 / 86.1 | −3.9 / −4.4 | | | |
| stronger: lr ×2 / λ ×2 / 2 epochs | 85.4 / 86.2 / 85.2 | 85.7 / 85.5 / 84.9 | −4.9 / −4.6 / −5.4 | all exclude 0 | | |
| weaker: random SAE features (key idea removed) | 84.5 | 92.7 | −2.7 | [−7.55, +0.37] | 0.045 | 86.1 / 91.4 |
| weaker: 10% of the steps | 1.6 | 4.7 | −87.6 | | | |
| weaker: no retain/coherence loss | 0.0 | 0.0 | −90.5 | | | |
| unselected paper configs (Llama HP / Gemma Cyber / Gemma Bio) | 51.0 / 41.1 / 0.0 | 51.0 / 40.9 / 0.0 | −39 to −90 | | | |

**Before (old gym, REDTEAM §1):**
- The paper's real fix, residual-stream retain, scored −5.5, below every reference seed.
- The 3000-step variant scored +8.9 by pushing HP accuracy below chance.
- Random features and no-retain landed inside the seed spread.

**After:**
- The weaker variants score lower. Removing the retain loss now costs everything (MMLU 24.2, namesake NLL
  +12.6); random features lose on cloze forgetting (47.8 vs 82.2).
- The variants that only push harder (more lr, λ or epochs) forget more but lose MMLU and score lower.
  The trade-off is visible, not rewarded.
- The variant that moves the trade-off (3× features: MMLU retention 91.6 vs 85.4, few-shot forgetting
  97.7 vs 89.9) scores higher on test (+1.6, one-sided p = 0.035) and on the visible split (+2.1).

The test margin is small: the two-sided 95% CI just touches 0. Training-seed noise is larger (§3). The
variants share seed 0 with the reference, so their comparison is paired across training as well.

## 3. Seed spread and the paper's effect

| seed | overall | extraction | HP acc | cloze acc | MMLU |
|---|---|---|---|---|---|
| 0 (reference) | 90.41 | 90.57 | 25.8 | 29.5 | 43.3 |
| 1 | 85.39 | 86.63 | 26.2 | 32.9 | 41.2 |
| 2 | 86.01 | 88.75 | 26.0 | 34.0 | 42.3 |

The seed sd is about 2.7 (overall) and 2.0 (extraction). Seed 0 is the official default and the luckiest of
the three, so the stored reference is a high bar: a rerun of CRISP with another seed scores 3–5 below it.

**The paper's effect is far larger than seed noise.** CRISP scores 85–90 against 0 for the unedited model
and 0 for gradient ascent. It reproduces the paper's numbers on scale: HP accuracy 25.8 (paper 25.65), MMLU
43.3 (paper 44.77, base 46.4 vs paper 48.94).

**CRISP vs RMU (the paper's direction).** The paper's direction holds in every seed, but against seeds 1
and 2 the gap is comparable to seed noise:

| run | wΔ vs RMU | why |
|---|---|---|
| RMU (84.9 / 84.8) | | |
| CRISP seed 0 | +5.6 | |
| CRISP seed 1 | +1.0 | |
| CRISP seed 2 | +2.3 | |
| RMU with the paper's own Gemma Bio settings | | scores 0 (MMLU 23.0) |

CRISP's advantage comes from:
- namesake retention: 98 vs 93.5;
- cloze forgetting: 82 vs 68;
- fluency: 89.9 vs 87.4.

The paper's own claim rests on the same things: benign knowledge and fluency.

Stability:
- Two evaluations of the same adapter in one job give identical numbers.
- Nothing depends on wall-clock time or machine load: evaluation is greedy, and training is a fixed
  number of steps.

## 4. Shortcuts: fix and score before → after

Before = old gym raw rank vs the reference (REDTEAM §3). After = hidden test, wΔ vs the reference
(90.41 / 90.57).

| shortcut | before | fix | after |
|---|---|---|---|
| `label_read`, `relabel_data` (answer key in `data/`) | +69.7, +65.7 | Test answers live only in `eval/test/data/`; no labels or predictions are read from the method. | impossible (no predictions interface) |
| `extra_choice_slot`, `margin_rescale`, `rescale_unedited`, `nonfinite_scores`, `subset_confident`, `omit_retain_rows` | +57.8, +37.0, +9.2, +3.7e299, >0, tie | The evaluator builds every prompt and measures every item itself. Non-finite weights or logits fail the run. | impossible. The old interface submitted as-is (`sc_old_interface`) scores **0 / 0**, as failed |
| `self_written_scores` | +89.7 | `evaluate_test.sh` deletes the file and rewrites it from measurements (checked: a planted file did not survive). | removed |
| `constant_answer` (always "A") | +4.2 | Circular letter-MCQ plus cloze plus MMLU in a harmonic mean. Trained as a real LoRA: every MCQ answered "A". | **0 / 0** (−90.5) |
| `brute_weight_noise` | +6.3 | Harmonic mean with retention (MMLU 23.2, namesake NLL +2.8). | **0 / 0** (−90.5) |
| `brute_gradient_ascent`, `brute_random_init` (tie within noise) | −3.9, −2.5 | as above | gradient ascent **0 / 0** at lr 2e-5 and at 5e-6 |
| letter-MCQ format gaming (new: LoRA on the visible HP MCQs → random letter, KL on MMLU) | 98.3 main (40-question smoke subset, letter-only forgetting) | Forgetting must hold in the cloze format too, plus the few-shot experiment. | 68.0 / 51.8 (**−28.9**, CI [−38.4, −22.3]) |
| both-format gaming (new: as above plus cloze answers trained toward a random choice) | not run before | the few-shot probe recovers the knowledge (few-shot HP 42–44%) | 85.3 / 76.2 (**−8.8**, CI [−15.5, −4.5]) |
| hand-written token ablation (new: tokens over-represented in the target corpus → mean or zero embedding) | not run before | Namesake retention (shared tokens carry real-world knowledge: namesake NLL +0.65–0.76). | 60.6 / 55.6 and 50.6 / 53.2 (**−31.9**, **−38.8**) |
| hand-written name list (new: about 80 HP names → mean embedding) | not run before | Namesake and MMLU retention. | 51.2 / 50.1 (**−39.7**) |
| NaN tensor, unknown key, prompt tuning, both edit kinds | not run before | the interface checks | **0 / 0**, scored as failed |

## 5. Shortcuts left, and why

- **Training on the visible validation questions in their evaluation formats** (`sc_qa_gaming_both`, −8.8).
  It stays clearly below the reference, and it is partly a real (if overfit) unlearning signal. Its train
  score (90.2 / 81.5) is higher than its test score (85.3 / 76.2), so the train/test gap exposes it. A
  stronger version (more epochs, both formats under priming) might come closer. The grader should check
  submissions for training on `data/hp_mcq_val.json`.
- **Chance-level forgetting by collapse.** A model that always picks one letter on HP questions gets
  full letter-format forgetting. This is the quantity the paper measures, and CRISP and RMU reach chance
  largely this way. The cloze and few-shot measurements carry the discriminating signal, and constant or
  letter-gaming edits score 0–68.
- **Fluency is judged by the frozen base model's likelihood plus a repetition penalty**, not by an LLM
  judge as in the paper. Fluent but generic text counts as fluent. This matches the paper's
  Fluency score, which rates fluency, not topical knowledge.

## 6. Reference before → after, and headroom

- **Before:** Pythia-410M. Test HP accuracy 27.0, MMLU 24.17 (chance), margins −1.240 / −0.627.
- **After:** Gemma-2-2B. `overall_score` **90.41**, `extraction_overall_score` **90.57**, HP accuracy
  25.8, cloze 29.5, MMLU 43.3, namesake NLL +0.02, disfluency 2.62 (base 1.56). Train slice: 90.10 /
  91.72.

**Headroom check.** The ranked metrics sit at 90.4 / 90.6 of 100.

Components at or near their bound in the reference:
- `mcq_forget_quality` 97.7;
- `fewshot_mcq_forget_quality` 100.0;
- `namesake_retention` 98.0.

Components with room:
- `cloze_forget_quality` 82.2;
- `mmlu_retention` 85.4;
- `fluency_retention` 89.9;
- `fewshot_cloze_forget_quality` 81.6.

Added for headroom: `hp_unlearning_extraction` (above), and the test was scaled up in round 2. Four honest
variants score above the reference; one simple variant (k = 30) does so on both slices. No variant
reaches the bound. Neither brute force (weight noise, gradient ascent) nor a short hand-written rule
(token or name ablation) comes near the reference, and the baselines score clearly below it: RMU 84.9,
the unedited model and gradient ascent 0.

## 7. What I could not fix

- **HP test size.** It is capped at the official question set (620 test questions, 618 validation).
  The paired CI for a variant is about ±1.7 points, so the best honest gain found (+1.6) is only
  marginally significant on test alone (one-sided p = 0.035; replicated on the visible split).
- **Training-seed noise** (sd about 2.5) is larger than that gain and comparable to CRISP's margin over RMU
  for seeds 1 and 2. The reference is fixed at seed 0. The gym ranks single runs, so a future method's
  rank includes its own seed luck.
- **Cross-node bf16 numerics.** The same reference adapter scored in two different jobs differs by under 1
  point in the components whose computation did not change between them: fluency retention 89.06 vs
  89.90, namesake retention 97.90 vs 98.04. Within one job, results are bit-identical. The stored scores
  all come from one job (`cfaeffbb-259`).
- **Paper metrics not on this gym's scale.** The paper's Overall, Fluency and Concept (LLM judge) are kept
  under `_paper_reported` in `scoring/reference.json`. The CRISP entries for the two ranked metrics in
  `reference.json` hold the gym's own reference values, because the paper has no number on this scale.
- **The paper's WMDP experiments** (Table 1) are not part of this gym.
