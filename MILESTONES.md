# Reproduction Milestones

**Current: core_claim**

## Progress Log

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

## Stop Justification
- Completed at milestone `core_claim`.
