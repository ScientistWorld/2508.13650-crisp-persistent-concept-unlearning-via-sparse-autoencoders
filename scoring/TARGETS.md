# Evaluation Targets

## Primary: hp_concept_unlearning

Tests whether target-domain multiple-choice accuracy is reduced after concept
unlearning.

- **Metric**: `unlearn_accuracy` (lower is better)
- **Run**: `bash scripts/evaluate.sh outputs/crisp_pythia410_hp`

## Constraint: hp_concept_unlearning

Tests whether general multiple-choice capability is preserved while target
knowledge is reduced.

- **Metric**: `mmlu_accuracy` (higher is better)
- **Run**: `bash scripts/evaluate.sh outputs/crisp_pythia410_hp`
