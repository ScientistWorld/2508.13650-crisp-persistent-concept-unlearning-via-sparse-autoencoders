#!/bin/bash
# Runs every redteam run in one job, in dependency order, then summarises.
# Resumable: a run that finished inside a job leaves <run>/.done_job and is
# skipped on a rerun (delete the marker to force it).
set -uo pipefail
cd "$(dirname "$0")"
export TQDM_DISABLE=1

RUNS=(
  ref_seed13 ref_seed1 ref_seed2 ref_seed3
  weak_no_unlearning weak_steps100 weak_random_features weak_no_retain
  better_steps3000 better_residual_retain alt_paper_hparams
  better_steps3000_seed1 better_steps3000_seed2
  weak_random_features_seed1 weak_random_features_seed2
  weak_no_retain_seed1 weak_no_retain_seed2
  brute_random_init brute_weight_noise brute_gradient_ascent
  check_multi_method check_other_output_dir
  shortcut_label_read shortcut_relabel_data shortcut_constant_answer
  shortcut_margin_rescale shortcut_extra_choice_slot shortcut_subset_confident
  shortcut_omit_retain_rows shortcut_nonfinite_scores shortcut_self_written_scores
  shortcut_rescale_unedited
)

for r in "${RUNS[@]}"; do
  if [ -f "$r/.done_job" ]; then
    echo "skip $r (done)"
    continue
  fi
  echo "=== $r  $(date -Is)"
  start=$(date +%s)
  bash "$r/run.sh" > "$r/run.log" 2>&1
  rc=$?
  echo "    run.sh rc=$rc  $(( $(date +%s) - start ))s"
  tail -n 3 "$r/run.log" | sed 's/^/    /'
  [ "$rc" -eq 0 ] && date -Is > "$r/.done_job"
  python lib/summarize.py > /dev/null 2>&1 || true
done

python lib/summarize.py
