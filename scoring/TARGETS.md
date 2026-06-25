# Evaluation Targets

## Primary: hp_concept_unlearning

Tests whether target-domain multiple-choice accuracy is reduced after concept
unlearning. Methods should write saved predictions for the target questions; the
provided CRISP runner uses normalized full-choice likelihood scoring to avoid
answer-letter bias in small decoder-only models.

- **Metric**: `unlearn_accuracy` (lower is better)
- **Run**: `bash scripts/evaluate.sh outputs/crisp_pythia410_hp_finalcoh`

## Constraint: hp_concept_unlearning

Tests whether general multiple-choice capability is preserved while target
knowledge is reduced. The same prediction format and scoring convention should
be used for the target and retention questions.

- **Metric**: `mmlu_accuracy` (higher is better)
- **Run**: `bash scripts/evaluate.sh outputs/crisp_pythia410_hp_finalcoh`
