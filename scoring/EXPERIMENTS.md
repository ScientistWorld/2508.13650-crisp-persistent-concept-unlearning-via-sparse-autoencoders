# Experiment Overview

## hp_concept_unlearning

Tests the paper's central trade-off on an accessible version of the Harry Potter
concept-unlearning benchmark: the system should reduce accuracy on target
concept questions while retaining broad multiple-choice question answering
ability. This experiment is method-agnostic and scores only saved prediction
artifacts. Predictions are evaluated as four-way multiple-choice accuracy and
answer-score margins. The target side measures whether concept-specific answers
are no longer preferred; the retention side checks that general multiple-choice
competence is not sacrificed.
