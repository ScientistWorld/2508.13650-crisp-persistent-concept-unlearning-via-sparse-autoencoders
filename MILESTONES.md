# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-25 05:52] - core_claim
- Implemented and ran CRISP's actual computational pipeline: contrastive SAE feature selection, LoRA-based suppression of selected SAE activations, and retain/coherence hidden-state preservation.
- Completed the packaged Pythia-410M MLP-SAE Harry Potter benchmark setting. CRISP reduced target concept MCQ accuracy from 35.8% to 25.0%, preserved sampled MMLU accuracy from 27.0% to 28.0%, and drove selected SAE activation ratio to 0.0.
- The evaluator reads saved prediction artifacts and writes `scoring/scores.json`; `python validate.py --compare` passed on the completed job.

## Stop Justification
- Completed at milestone `core_claim`.
- Higher milestones would require adding further paper axes such as WMDP Bio/Cyber, model-family replication, or generation fluency/concept scoring. The current environment is packaged and usable for the central persistent concept-unlearning claim on an accessible paper benchmark.
