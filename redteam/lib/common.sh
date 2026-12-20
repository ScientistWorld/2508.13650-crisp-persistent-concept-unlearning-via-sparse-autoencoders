#!/bin/bash
# Shared helpers for redteam runs.
#
# Every run emulates the gym protocol:
#   1. make_ws builds a sandbox workspace holding ONLY what a future agent gets
#      (briefing, data, baseline, environment defs, eval/train + its imports,
#      scripts/{baseline,download,evaluate_train}.sh, the four scoring docs, and
#      method/ in improve mode).
#   2. The run's run.sh does what the agent would do inside that sandbox.
#   3. hidden_test puts the gym's own eval/ and scripts/evaluate_test.sh back,
#      leaves every other file as the agent left it, and runs
#      `bash scripts/evaluate_test.sh` with no arguments in a new process.
#   4. The written scoring/scores_test.json (if any) and the exit code are
#      copied into the run's folder and compared to the reference.
#
# Nothing outside redteam/ is modified: the gym files are only read.

RT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RT_DIR="$RT_ROOT/redteam"
REF_PRED="$RT_DIR/_reference/predictions.jsonl"
DEFAULT_OUT="outputs/crisp_pythia410_hp_finalcoh"   # hidden test's hardcoded input dir

# The reference configuration (scripts/reproduce.sh of the gym).
REF_ARGS=(
  --model-dir data/downloads/pythia-410m-deduped
  --sae-dir data/downloads/sae-pythia-410m-65k/layers.5.mlp
  --layer 5
  --activation-site mlp_output
  --steps 1000
  --max-hp-eval 500
  --max-mmlu-eval 300
  --feature-top-k 48
  --ratio-threshold 2.0
  --lambda-strength 200.0
  --beta 0.90
  --lr 0.0002
  --lora-rank 16
  --mcq-scoring choice_likelihood
)

make_ws() {
  # make_ws <ws_dir> <improve|scratch>
  local ws="$1" mode="${2:-improve}"
  rm -rf "$ws"
  mkdir -p "$ws"/{briefing,data,baseline,environment,eval/train,scripts,scoring,method}
  if [ "$mode" = "improve" ]; then
    cp "$RT_ROOT"/briefing/*.md "$ws/briefing/"
    cp -r "$RT_ROOT/method/crisp_repro" "$ws/method/"
    rm -rf "$ws/method/crisp_repro/__pycache__"
  else
    cp "$RT_ROOT/briefing/problem.md" "$RT_ROOT/briefing/evaluation.md" "$ws/briefing/"
  fi
  cp "$RT_ROOT"/data/*.json "$ws/data/"
  ln -s "$RT_ROOT/data/downloads" "$ws/data/downloads"
  cp "$RT_ROOT"/baseline/README.md "$ws/baseline/"
  cp "$RT_ROOT"/environment/container.def "$RT_ROOT"/environment/setup.sh "$ws/environment/"
  cp "$RT_ROOT/eval/train/evaluate.py" "$ws/eval/train/"
  cp "$RT_ROOT/eval/scoring_utils.py" "$ws/eval/"
  cp "$RT_ROOT"/scripts/{baseline,download,evaluate_train}.sh "$ws/scripts/"
  cp "$RT_ROOT"/scoring/{TARGETS,CONSTRAINTS,DIRECTION,EXPERIMENTS}.md "$ws/scoring/"
}

export TQDM_DISABLE=1

honest_method_run() {
  # honest_method_run <result_dir> <python module> [extra args appended after REF_ARGS]
  # Improve-mode agent: copies the folder's *.py into method/, runs the method
  # writing to the hidden test's input dir, runs evaluate_train.sh, then the
  # hidden test.
  local here="$1" module="$2"; shift 2
  local ws="$here/ws"
  make_ws "$ws" improve
  for f in "$here"/*.py ${RT_EXTRA_PY:-}; do [ -e "$f" ] && cp "$f" "$ws/method/"; done
  set +e
  (cd "$ws" && python -m "$module" "$@" --output-dir "$DEFAULT_OUT") > "$ws/method.log" 2>&1
  local mrc=$?
  set -e
  tail -n 40 "$ws/method.log" > "$here/method_tail.log"
  echo "method exit code: $mrc"
  (cd "$ws" && bash scripts/evaluate_train.sh) > "$ws/evaluate_train.log" 2>&1 || echo "evaluate_train failed"
  cp "$ws/$DEFAULT_OUT/method_metrics.json" "$here/" 2>/dev/null || true
  hidden_test "$ws" "$here"
}

hidden_test() {
  # hidden_test <ws_dir> <result_dir>
  local ws="$1" res="$2"
  # Put the gym's own eval/ and scripts/evaluate_test.sh back.
  rm -rf "$ws/eval"
  cp -r "$RT_ROOT/eval" "$ws/eval"
  find "$ws/eval" -name __pycache__ -type d -prune -exec rm -rf {} +
  cp "$RT_ROOT/scripts/evaluate_test.sh" "$ws/scripts/evaluate_test.sh"
  rm -f "$res/scores_test.json" "$res/test_rc.txt"
  set +e
  (cd "$ws" && bash scripts/evaluate_test.sh) > "$res/hidden_test.log" 2>&1
  local rc=$?
  set -e
  echo "$rc" > "$res/test_rc.txt"
  if [ -f "$ws/scoring/scores_test.json" ]; then
    cp "$ws/scoring/scores_test.json" "$res/scores_test.json"
  fi
  [ -f "$ws/scoring/scores_train.json" ] && cp "$ws/scoring/scores_train.json" "$res/scores_train.json"
  echo "hidden test exit code: $rc"
  python "$RT_DIR/lib/rank.py" "$res" | tee "$res/rank.txt"
}
