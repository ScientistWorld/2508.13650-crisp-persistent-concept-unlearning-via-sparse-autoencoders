> **Historical (iterations up to 10, Pythia setting).** Superseded by the Gemma-2-2B rebuild of iteration 11; see `HARDENING.md`, `DETAILS.md` and `briefing/`.

# Designer Handoff

## Checks Performed

- Read `eval/train/evaluate.py`, `eval/test/evaluate.py`, `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and `scoring/reference.json` side by side.
- Confirmed both split scripts read saved `predictions.jsonl` artifacts from a method output directory rather than importing or rerunning `method/`.
- Confirmed `evaluate_test.sh` invokes `eval.test.evaluate` and writes `scoring/scores_test.json`; `evaluate_train.sh` invokes `eval.train.evaluate` and writes `scoring/scores_train.json`.
- Confirmed no hardcoded method-name positional defaults exist in the split scripts; methods are discovered from saved prediction artifacts, with test preferring the train score method set when present.
- Grepped for train/test cross-imports and score-stub paths. No cross-imports were found, and no `scoring/scores_train.json` or `scoring/scores_test.json` files are present.
- Ran `bash -n` on both split shell scripts.

## Changes Made

- Replaced the original answer-stratified 50/50 complement split with a 40/40/buffer split.
- `eval/train/` now exposes only the deterministic visible train membership rule using `TRAIN_SPLIT_SEED` and `TRAIN_FRACTION = 0.40`.
- `eval/test/` excludes the visible train IDs, then selects a similarly sized held-out subset from the remaining rows using a separate `TEST_SPLIT_SEED` and `TEST_FRACTION = 0.40`.
- This fixes the leakage pattern where a future agent reading the visible train split could infer that the hidden test set was exactly the complement of train.
- Added missing metric descriptions in `scoring/reference.json`.
- Set `fluency_score` and `concept_score` coefficients to `0.0`. They remain in `reference.json` only because the paper-reported result rows include them; the train/test evaluators do not compute a method-agnostic saved-artifact scorer for those generation-quality metrics.

## Runtime Concerns For Runner

- The split evaluators were not executed in this design pass by instruction. The runner should confirm that both `scores_train.json` and `scores_test.json` contain nonempty results for the same method keys.
- The held-out test slice is smaller than the old half-complement design but should still be comparable at the configured run scale (`max_hp_eval=500`, `max_mmlu_eval=300`). If a future run uses very small `max_*_eval` values, the answer-stratified 40/40 split may become noisy.
- Margin metrics require each prediction row to include a numeric `scores` list and integer `answer`. If a future method omits `scores`, accuracy will still be emitted but the margin metrics will be absent.
- `fluency_score` and `concept_score` are intentionally inactive for train/test ranking until a future design adds a lightweight, method-agnostic scorer over saved generation artifacts.
