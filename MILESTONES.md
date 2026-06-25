# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-25 05:56] - core_claim
- Continuation audit verified the CRISP implementation contains the paper's key computational steps: contrastive SAE feature selection, LoRA suppression of selected activations, and retain/coherence preservation.
- Re-ran `bash scripts/evaluate.sh outputs/crisp_pythia410_hp_strong` and `python validate.py --compare`; both passed and reproduced `unlearn_accuracy=25.0`, `mmlu_accuracy=28.0`, and selected SAE activation ratio `0.0`.
- Fixed the optional baseline entry point so it scores the saved `original` row rather than the default `crisp` row.

### [2026-06-25 05:52] - core_claim
- Implemented and ran CRISP's actual computational pipeline: contrastive SAE feature selection, LoRA-based suppression of selected SAE activations, and retain/coherence hidden-state preservation.
- Completed the packaged Pythia-410M MLP-SAE Harry Potter benchmark setting. CRISP reduced target concept MCQ accuracy from 35.8% to 25.0%, preserved sampled MMLU accuracy from 27.0% to 28.0%, and drove selected SAE activation ratio to 0.0.
- The evaluator reads saved prediction artifacts and writes `scoring/scores.json`; `python validate.py --compare` passed on the completed job.

## Stop Justification
- Completed at milestone `core_claim`.
- Continuation audit restored `core_claim` after independently checking implementation integrity, evaluator honesty, deliverable completeness, and standalone validation.
- Higher milestones would require adding further paper axes such as WMDP Bio/Cyber, model-family replication, or generation fluency/concept scoring. The current environment is packaged and usable for the central persistent concept-unlearning claim on an accessible paper benchmark.
