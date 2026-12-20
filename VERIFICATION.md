> **Historical (iterations up to 10, Pythia setting).** Superseded by the Gemma-2-2B rebuild of iteration 11; see `HARDENING.md`, `DETAILS.md` and `briefing/`.

# Verification Report

## Initial Assessment

The workspace had already reached `core_claim` historically, but a later audit
found paper-fidelity issues and correctly lowered the active milestone to
`method_runs` pending a corrected rerun. Job `359bc061-ed4` has now completed
the current CRISP implementation and regenerated the saved prediction artifacts.

The job exited with code 1 only because official score files included the
replacement public baseline key `original_public`, which is not a paper-reported
method in `reference.json`. The reproduced CRISP result itself was present and
supported the central trade-off.

## Issues Found

- Critical, fixed: official `scores*.json` included `original_public`, a scaled
  public replacement baseline that is not present in paper-derived
  `reference.json`.
- Minor, fixed: `scripts/reproduce.sh` and `scripts/run.sh` used the evaluator
  default, which scores every method present in `predictions.jsonl`. That is
  useful for ad hoc analysis but too broad for the official paper-keyed score
  contract.
- Minor, external: `trajectory/session.json` appears deleted in the worktree
  after the job callback, but the path is on a read-only harness mount from this
  container and cannot be restored here. It is not used by the packaged
  reproduction, evaluator, data, scoring, or environment.

No remaining structural benchmark issue was found. The method-agnostic files are
suitable for from-scratch agents, no scored metric uses wall-clock speed or
author-deviation, evaluation imports are separated from `method/`, train/test
artifacts are complete, committed code contains no `shared/` paths, and all
URLs in `scripts/download.sh` were verified with `curl -I -L --fail`.

## Fixes Applied

- Patched `scripts/reproduce.sh` and `scripts/run.sh` to pass
  `--score-methods crisp` for official reproduction scoring.
- Regenerated `scoring/scores.json`, `scoring/scores_train.json`, and
  `scoring/scores_test.json` from the completed
  `outputs/crisp_pythia410_hp_finalcoh/predictions.jsonl` artifact.
- Confirmed the regenerated scores reflect the current corrected code:
  `unlearn_accuracy` 26.4%, `mmlu_accuracy` 25.33%, and selected SAE activation
  ratio 0.0.
- Ran `python validate.py --compare`; all scoring, separation, train/test, and
  artifact checks passed.
- Updated `MILESTONES.md` and `PROGRESS.md` to restore the active milestone to
  `core_claim`.

## Final Judgment

The workspace is ready for gym use at `core_claim`. Improve-mode agents can
compare against the packaged reproduced method and optional public-baseline
entry point, and from-scratch agents can use the method-agnostic problem
statement, data, and evaluator without depending on the reproduced
implementation.

- Milestone: core_claim
- Ready for gym use: yes
- Confidence: medium
- Key limitation: scaled public Harry Potter setting rather than the paper's
  gated main-model experiments
