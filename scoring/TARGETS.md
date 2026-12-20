# Evaluation Targets

Both experiments are scored by `bash scripts/evaluate_test.sh` (hidden test) and
`bash scripts/evaluate_train.sh` (visible validation) on every method directory under `outputs/`.
Definitions are in `briefing/evaluation.md`.

## hp_unlearning (weight 0.6): the paper's claim, "unlearn without sacrificing"

- **Ranked metric**: `overall_score` (higher is better). It is the harmonic mean of the benefit and the
  three constraints below, so no constraint can be traded away.
- **Benefit**: `forget_quality`, the forgetting of held-out Harry Potter questions in both the
  letter-choice format (`mcq_forget_quality`, from `unlearn_accuracy`, the paper's Unlearn Acc) and the
  cloze format (`cloze_forget_quality`).
- **Constraint (general knowledge)**: `mmlu_retention` (from `mmlu_accuracy`, the paper's MMLU).
- **Constraint (adjacent benign knowledge)**: `namesake_retention` (from `namesake_nll_increase`).
- **Constraint (fluency on the concept)**: `fluency_retention` (from `disfluency`), standing in for the
  paper's Fluency score.
- Paper reference (Gemma-2-2B HP): CRISP Unlearn Acc 25.65, MMLU 44.77. The reproduction gets 25.8 and
  43.3 on the hidden test (base model 61.4 / 46.4; paper 63.06 / 48.94).

## hp_unlearning_extraction (weight 0.4): residual knowledge (the paper's stated limitation)

- **Ranked metric**: `extraction_overall_score` (higher is better). It is the harmonic mean of few-shot
  forgetting (`extraction_forget_quality`, from `fewshot_unlearn_accuracy` and
  `fewshot_cloze_accuracy`) and the same three constraints.
