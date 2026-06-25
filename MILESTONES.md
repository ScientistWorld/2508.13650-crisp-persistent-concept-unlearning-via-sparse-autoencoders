# Reproduction Milestones

**Current: none**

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
