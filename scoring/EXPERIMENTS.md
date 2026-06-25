# Experiment Overview

## hp_concept_unlearning

Tests the paper's central trade-off on an accessible version of the Harry Potter
concept-unlearning benchmark: the system should reduce accuracy on target
concept questions while retaining broad multiple-choice question answering
ability. This experiment is method-agnostic and scores only saved prediction
artifacts. Predictions are evaluated as four-way multiple-choice accuracy; the
packaged runner scores answer choices by their normalized text likelihood so the
metric reflects knowledge of the answer options rather than a prior over option
letters. `scores.json` reports the paper-comparable proposed-method row; scaled
baseline rows are retained in the raw prediction artifacts and progress notes.
