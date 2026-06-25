# Verification Report

## Initial Assessment

The workspace entered final verification at `core_claim`. The reproduced method
had completed a scaled Harry Potter concept-unlearning run, and the existing
scores supported the central trade-off: target accuracy decreased while retained
multiple-choice performance was preserved on the sampled public setting.

The claimed milestone was justified, but several benchmark-facing files needed
cleanup before the workspace was ready as a reusable gym.

## Issues Found

- Minor: `briefing/evaluation.md`, `scoring/EXPERIMENTS.md`,
  `scoring/TARGETS.md`, and `scoring/CONSTRAINTS.md` contained method-specific
  wording that was not appropriate for from-scratch scientist agents.
- Minor: the generic evaluator was still named after the reproduced method, and
  `scripts/baseline.sh` referenced the old module name.
- Minor: `scoring/reference.json` described the scaled reproduction with
  method-specific resource language.
- Minor: tracked harness files in the workspace root appear as read-only
  external mounts (`README.md`, `manifest.json`, and `trajectory/`). They could
  not be modified from this container, so they were left out of the benchmark
  changes.
- Minor: an initial final-verification pass wrote the scaled public baseline
  under the paper's `original` key in `scores*.json`, which failed the stricter
  paper-consistency check.

No critical scoring issue was found. No wall-clock metric is scored, evaluation
reads saved method artifacts, and the train/test split artifacts are complete.

## Fixes Applied

- Rewrote the method-agnostic problem/evaluation-facing documentation to
  describe only the task, artifact contract, metrics, constraints, and allowed
  research direction.
- Renamed `eval/evaluate_crisp_outputs.py` to
  `eval/evaluate_predictions.py`, updated `scripts/evaluate.sh` and
  `scripts/baseline.sh`, and kept evaluation independent from `method/`.
- Removed method-specific diagnostics from the top-level, train, and test score
  outputs so future methods are judged only on reusable artifact metrics.
- Kept replacement-baseline rows out of the official score files so no scaled
  public baseline is written under the paper's gated `original` key.
- Regenerated the official score artifacts after that change and confirmed the
  stricter validator passes.
- Regenerated `scoring/scores.json`, `scoring/scores_train.json`, and
  `scoring/scores_test.json` from the saved prediction artifact.
- Verified all URLs in `scripts/download.sh` with `curl -I -L --fail`; every
  listed Hugging Face artifact returned HTTP 200.
- Ran `python validate.py --compare`; all scoring, separation, train/test, and
  artifact checks passed.

## Final Judgment

This workspace is ready for gym use. Improve-mode agents can compare against
the packaged reproduced method and optional baseline script, and from-scratch
agents can use the method-agnostic problem statement, data, and evaluator
without depending on the reproduced implementation.

- Milestone: core_claim
- Ready for gym use: yes
- Confidence: medium
- Key limitation: scaled public Harry Potter setting rather than the paper's
  gated main-model experiments
