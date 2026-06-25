# Reproduction Milestones

**Current: core_claim**

## Progress Log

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

## Stop Justification
- Core claim is restored after the corrected final-layer-coherence run. Higher
  milestones would require additional axes beyond the available scaled public
  setup, such as generation-based fluency/concept metrics or another public
  model family with matching SAEs.
