# Evaluation

The paper evaluates unlearning with multiple-choice accuracy on target-domain
questions, retention with benign in-domain or general multiple-choice accuracy,
and generation quality with fluency/concept scores. Lower target accuracy is
better because the goal is to remove the target knowledge; higher retain
accuracy is better.

This scaled environment first implements the Harry Potter concept-unlearning
setting from Appendix B. `scripts/evaluate.sh` reads prediction artifacts from a
method output directory and writes `scoring/scores.json`. The evaluator does not
import or rerun code from `method/`.
