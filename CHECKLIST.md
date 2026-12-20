> **Historical (iterations up to 10, Pythia setting).** Superseded by the Gemma-2-2B rebuild of iteration 11; see `HARDENING.md`, `DETAILS.md` and `briefing/`.

# Checklist

- [x] Read paper and identify method, data, metrics, and reported numbers.
- [x] Clone and inspect official code release.
- [x] Fill `briefing/` files.
- [x] Create method runner for the actual CRISP algorithm.
- [x] Create method-agnostic evaluator and scoring reference.
- [x] Download required public model and SAE resources.
- [x] Complete first compute job successfully.
- [x] Update `scoring/scores.json` from completed run.
- [x] Decide and record next milestone after job results.
- [x] Run stronger 160M setting to test the core claim.
- [x] Run Pythia-410M MLP-SAE setting to improve MCQ signal.
- [x] Run Pythia-410M MLP-SAE setting with full-choice likelihood MCQ scoring.
- [x] Run stronger Pythia-410M choice-likelihood setting.
- [x] Include answer-margin constraint metrics in the default evaluator output.
- [ ] Rerun corrected paper-equation CRISP implementation and regenerate scores.
