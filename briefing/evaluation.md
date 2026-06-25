# Evaluation

The paper evaluates unlearning with multiple-choice accuracy on target-domain
questions, retention with benign in-domain or general multiple-choice accuracy,
and generation quality with fluency/concept scores. Lower target accuracy is
better because the goal is to remove the target knowledge; higher retain
accuracy is better.

This scaled environment first implements the Harry Potter concept-unlearning
setting from Appendix B. `scripts/evaluate.sh` reads prediction artifacts from a
method output directory and writes `scoring/scores.json`. The evaluator does not
import or rerun code from `method/`. For decoder-only open models, the default
method script scores each answer by normalized log-likelihood of the full choice
text under the same question prompt, rather than only the next letter token; this
avoids measuring a formatting prior when the small replacement model has weak
letter-following behavior.

The packaged prediction artifact includes both rows produced by the run: the
unedited public replacement model (`original`) and the CRISP-edited model
(`crisp`). `scores.json` reports the CRISP row under the paper's method key so
validation compares reproduced method behavior to the paper's CRISP row. The
scaled public baseline is documented in `PROGRESS.md` and can be scored with
`scripts/baseline.sh`, but it is not written under the paper's `original` key in
final scores because the paper's original row uses a gated base model.
