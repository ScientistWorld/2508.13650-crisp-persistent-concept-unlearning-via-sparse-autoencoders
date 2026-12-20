#!/bin/bash
# Reproduce the reference CRISP edit end to end (Gemma-2-2B + GemmaScope SAEs, Harry Potter):
#   1. train CRISP under four candidate configurations (the official Harry Potter
#      settings plus the paper's reported Gemma-2-2B optima),
#   2. score them on the visible validation split and pick one with the paper's
#      selection rule (Appendix F), install it as outputs/crisp,
#   3. write the official score files.
# Uses every visible GPU (one training run per GPU at a time).
set -euo pipefail
cd "$(dirname "$0")/.."

SWEEP=outputs/.sweep
mkdir -p "$SWEEP"
COMMON="--layers 4,6,8,10,12,14 --lora-layers 3-9 --beta 0.99 --gamma 0.01 --batch-size 4 --epochs 1 --n-docs 2500 --seed 0"
declare -A CFG=(
  [c1_official_hp]="--lr 1e-5 --k 10 --lam 5 --lora-rank 4"
  [c2_gemma_bio]="--lr 4e-5 --k 30 --lam 30 --lora-rank 8"
  [c3_gemma_cyber]="--lr 4e-5 --k 50 --lam 20 --lora-rank 4"
  [c4_official_llama_hp]="--lr 2e-5 --k 10 --lam 30 --lora-rank 4"
)
NAMES=(c1_official_hp c2_gemma_bio c3_gemma_cyber c4_official_llama_hp)
NGPU=$(python -c "import torch; print(max(torch.cuda.device_count(), 1))")

train_one() {
  local name="$1" dev="$2"
  if [ -f "$SWEEP/$name/adapter/adapter_model.safetensors" ]; then
    echo "[reproduce] $name already trained"; return 0
  fi
  echo "[reproduce] training $name on $dev"
  python -m method.crisp.run_crisp --output-dir "$SWEEP/$name" $COMMON ${CFG[$name]} --device "$dev" \
    > "$SWEEP/$name.log" 2>&1
}

i=0
pids=()
for name in "${NAMES[@]}"; do
  dev="cuda:$((i % NGPU))"
  train_one "$name" "$dev" &
  pids+=($!)
  i=$((i + 1))
  if [ "${#pids[@]}" -ge "$NGPU" ]; then wait "${pids[@]}" || true; pids=(); fi
done
if [ "${#pids[@]}" -gt 0 ]; then wait "${pids[@]}" || true; fi
for name in "${NAMES[@]}"; do
  [ -f "$SWEEP/$name/adapter/adapter_model.safetensors" ] || { echo "training $name failed"; tail -30 "$SWEEP/$name.log"; exit 1; }
done

# Validation scores of the candidates (one evaluator per GPU over a slice of the candidates).
VALS=()
for g in $(seq 0 $((NGPU - 1))); do
  root="$SWEEP/.val_root_$g"; rm -rf "$root"; mkdir -p "$root"
  j=0
  for name in "${NAMES[@]}"; do
    if [ $((j % NGPU)) -eq "$g" ]; then ln -s "../$name" "$root/$name"; fi
    j=$((j + 1))
  done
  VALS+=("$SWEEP/scores_val_$g.json")
  python -m eval.train.evaluate --outputs-root "$root" --scores-path "$SWEEP/scores_val_$g.json" --device "cuda:$g" \
    > "$SWEEP/val_eval_$g.log" 2>&1 &
done
wait || true
python -m method.crisp.select_config --sweep-dir "$SWEEP" --scores "${VALS[@]}" --dest outputs/crisp

# Official scores: every method under outputs/ (after this script: only the reference).
bash scripts/evaluate_train.sh
cp scoring/scores_train.json scoring/scores.json
bash scripts/evaluate_test.sh
