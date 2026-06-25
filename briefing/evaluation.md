# Evaluation

The paper evaluates unlearning with multiple-choice accuracy on target-domain
questions, retention with benign in-domain or general multiple-choice accuracy,
and generation quality with fluency/concept scores. Lower target accuracy is
better because the goal is to remove the target knowledge; higher retain
accuracy is better.

This scaled environment implements the Harry Potter concept-unlearning setting
from Appendix B. `scripts/evaluate.sh` reads prediction artifacts from a method
output directory and writes `scoring/scores.json`. The evaluator does not import
or rerun code from `method/`.

Methods should write `predictions.jsonl` with one row per question and method:
`experiment`, `method`, `question_id`, and `scores`. Extra fields such as
`answer`, `prediction`, and `correct` may be present for inspection, but the
evaluator ignores them and loads authoritative labels from `data/`. The
`scores` field is a four-element list of answer-choice scores on a common scale
where larger means the method prefers that answer. The provided evaluation
computes four-way accuracy and the margin between the correct answer score and
the best wrong answer score. Lower target accuracy and lower target margin
indicate stronger unlearning; higher retention accuracy and higher retention
margin indicate better preservation.
