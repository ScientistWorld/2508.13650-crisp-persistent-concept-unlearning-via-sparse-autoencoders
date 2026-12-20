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
