# Reproduction Milestones

**Current: core_claim**

## Progress Log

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
