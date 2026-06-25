# Evaluation Targets

## Primary: hp_concept_unlearning

Tests whether target-domain multiple-choice accuracy is reduced after concept
unlearning. Methods should write saved predictions for the target questions
using the artifact format described in `briefing/evaluation.md`.

- **Metric**: `unlearn_accuracy` (lower is better)
- **Secondary metric**: `unlearn_answer_margin` (lower is better)
- **Run**: `bash scripts/evaluate.sh <output_dir>`

## Constraint: hp_concept_unlearning

Tests whether general multiple-choice capability is preserved while target
knowledge is reduced. The same prediction format and scoring convention should
be used for the target and retention questions.

- **Metric**: `mmlu_accuracy` (higher is better)
- **Secondary metric**: `mmlu_answer_margin` (higher is better)
- **Run**: `bash scripts/evaluate.sh <output_dir>`
