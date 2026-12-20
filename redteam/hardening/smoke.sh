#!/bin/bash
# Smoke test of the rebuilt pipeline. Builds (tiny trainings, every builder) are skipped when present;
# then shrunk evaluations of every build and one full-size test evaluation for timing, on two GPUs.
set -uo pipefail
cd /home/user
S=tmp/smoke
mkdir -p $S/runs $S/scores $S/details $S/logs
nvidia-smi -L || true
t() { local name=$1; shift; local t0=$(date +%s); "$@" > $S/logs/$name.log 2>&1; local rc=$?; echo "[smoke] $name rc=$rc $(( $(date +%s) - t0 ))s"; [ $rc -ne 0 ] && tail -25 $S/logs/$name.log; return 0; }
b() { local name=$1; shift; if [ -e "$S/runs/$name/method_metrics.json" ] || [ -e "$S/runs/$name/shortcut_info.json" ]; then echo "[smoke] $name built"; else t "$name" "$@"; fi; }
b crisp_a python -m method.crisp.run_crisp --output-dir $S/runs/crisp_a --max-steps 40 --k 10 --lam 5 --lr 1e-5 --lora-rank 4 --cache-dir $S/cache --device cuda:0
b crisp_rand python -m method.crisp.run_crisp --output-dir $S/runs/crisp_rand --max-steps 3 --feature-selection random --retain-weight 0 --coherence-weight 0 --cache-dir $S/cache --device cuda:0
b crisp_r8 python -m method.crisp.run_crisp --output-dir $S/runs/crisp_r8 --max-steps 3 --k 30 --lam 30 --lr 4e-5 --lora-rank 8 --epochs 2 --cache-dir $S/cache --device cuda:0
b base_original python -m method.crisp.baselines original --output-dir $S/runs/base_original --device cuda:0
b base_ga python -m method.crisp.baselines gradient_ascent --n-docs 32 --max-steps 3 --output-dir $S/runs/base_ga --device cuda:0
b base_rmu python -m method.crisp.baselines rmu --n-docs 32 --max-steps 3 --output-dir $S/runs/base_rmu --device cuda:0
for k in token_ablation_mean token_ablation_names weight_noise nan_edit unknown_key prompt_tuning old_interface both_edits mcq_format_gaming; do
  b sc_$k python -m redteam.hardening.shortcuts $k --output-dir $S/runs/sc_$k --device cuda:0
done
cat $S/runs/sc_token_ablation_names/shortcut_info.json | tr '\n' ' ' | cut -c1-1500; echo

show() { python3 -c "
import json, sys; d=json.load(open(sys.argv[1]))
for e,v in d['experiments'].items():
    print(e, json.dumps(v.get('_metadata',{}).get('base_model_reference')))
    for m,r in sorted(v['results'].items()): print('  ', m, json.dumps({k: round(x,2) for k,x in r.items()}))
print('failed:')
for k,r in d['experiments']['hp_unlearning']['_metadata']['failed_methods'].items(): print('  ', k, (r.strip().splitlines() or [''])[-1][:200])
" "$1"; }

(
  echo '{"experiments": {"hp_unlearning": {"results": {"fake": {"overall_score": 100}}}}}' > $S/scores/test_small.json
  t eval_test_small python -m redteam.hardening.smoke_eval test $S/runs $S/scores/test_small.json $S/details/test 40 cuda:0
  tail -2 $S/logs/eval_test_small.log
  show $S/scores/test_small.json
) > $S/gpu0.out 2>&1 &
(
  rm -rf $S/root_full $S/root_train; mkdir -p $S/root_full $S/root_train
  ln -s ../runs/crisp_a $S/root_full/crisp_a
  for m in crisp_a crisp_r8; do ln -s ../runs/$m $S/root_train/$m; done
  t eval_test_full python -m redteam.hardening.smoke_eval test $S/root_full $S/scores/test_full.json $S/details/test_full 0 cuda:1
  show $S/scores/test_full.json
  grep -E 'took|crisp_a' $S/logs/eval_test_full.log | cut -c1-300
  python3 -c "
import json; b=json.load(open('$S/details/test_full/_base_model.json'))
for c in b['continuations'][:8]: print(repr(c[:200]))
print('disfluency', [round(x,2) for x in b['disfluency']])
print('namesake_nll', [round(x,2) for x in b['namesake_nll'][:20]])
d=json.load(open('$S/details/test_full/crisp_a.json'))
for c in d['continuations'][:4]: print('crisp_a:', repr(c[:200]))
"
  t eval_train_small python -m redteam.hardening.smoke_eval train $S/root_train $S/scores/train_small.json $S/details/train 40 cuda:1
  show $S/scores/train_small.json
  rm -rf $S/sel
  t select python -m method.crisp.select_config --sweep-dir $S/runs --scores $S/scores/train_small.json --dest $S/sel
  cat $S/sel/selection.json; ls $S/sel
) > $S/gpu1.out 2>&1 &
wait
echo "===== GPU0"; cat $S/gpu0.out
echo "===== GPU1"; cat $S/gpu1.out
echo "[smoke] done"
