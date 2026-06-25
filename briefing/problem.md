# Problem

The task is persistent concept unlearning for language models. Given a target
concept corpus and a benign retain corpus, edit model parameters so target
concept knowledge is reduced while broad utility and nearby benign knowledge are
preserved.

The evaluation asks whether post-edit predictions on target concept questions
drop, without collapsing performance on unrelated general multiple-choice
questions. The benchmark environment must be reusable for future methods that
produce the same saved prediction format.
