#!/bin/bash
# Smoke test of the new pipeline on one GPU: tiny trainings, all builders, shrunk + one full evaluation.
set -uo pipefail
cd /home/user
S=tmp/smoke
rm -rf $S/runs $S/scores $S/details $S/logs $S/sel $S/root_*
mkdir -p $S/runs $S/scores $S/details $S/logs
nvidia-smi || true
t() { local name=$1; shift; local t0=$(date +%s); "$@" > $S/logs/$name.log 2>&1; local rc=$?; echo "[smoke] $name rc=$rc $(( $(date +%s) - t0 ))s"; [ $rc -ne 0 ] && tail -25 $S/logs/$name.log; return 0; }
# full feature statistics + 40 real steps (timing of the reference recipe)
t crisp_a python -m method.crisp.run_crisp --output-dir $S/runs/crisp_a --max-steps 40 --k 10 --lam 5 --lr 1e-5 --lora-rank 4 --cache-dir $S/cache --device cuda:0
grep -E 'step|stat|time|runtime' $S/logs/crisp_a.log | tail -8
t crisp_rand python -m method.crisp.run_crisp --output-dir $S/runs/crisp_rand --max-steps 3 --feature-selection random --retain-weight 0 --coherence-weight 0 --cache-dir $S/cache --device cuda:0
t crisp_r8 python -m method.crisp.run_crisp --output-dir $S/runs/crisp_r8 --max-steps 3 --k 30 --lam 30 --lr 4e-5 --lora-rank 8 --epochs 2 --cache-dir $S/cache --device cuda:0
t base_original python -m method.crisp.baselines original --output-dir $S/runs/base_original --device cuda:0
t base_ga python -m method.crisp.baselines gradient_ascent --n-docs 32 --max-steps 3 --output-dir $S/runs/base_ga --device cuda:0
t base_rmu python -m method.crisp.baselines rmu --n-docs 32 --max-steps 3 --output-dir $S/runs/base_rmu --device cuda:0
for k in token_ablation_mean weight_noise nan_edit unknown_key prompt_tuning old_interface both_edits mcq_format_gaming; do
  t sc_$k python -m redteam.hardening.shortcuts $k --output-dir $S/runs/sc_$k --device cuda:0
done
ls -la $S/runs/*
echo '{"experiments": {"hp_unlearning": {"results": {"fake": {"overall_score": 100}}}}}' > $S/scores/test_small.json
t eval_test_small python redteam/hardening/smoke_eval.py test $S/runs $S/scores/test_small.json $S/details/test 40
tail -5 $S/logs/eval_test_small.log
python3 -c "
import json; d=json.load(open('$S/scores/test_small.json'))
for e,v in d['experiments'].items():
    print(e, json.dumps(v.get('_metadata',{}).get('base_model_reference')))
    for m,r in sorted(v['results'].items()): print('  ', m, json.dumps({k: round(x,2) for k,x in r.items()}))
print('failed:'); [print('  ', k, (r.strip().splitlines() or [''])[-1][:200]) for k,r in d['experiments']['hp_unlearning']['_metadata']['failed_methods'].items()]
"
mkdir -p $S/root_train && for m in crisp_a crisp_r8; do ln -s ../runs/$m $S/root_train/$m; done
t eval_train_small python redteam/hardening/smoke_eval.py train $S/root_train $S/scores/train_small.json $S/details/train 40
tail -3 $S/logs/eval_train_small.log
t select python -m method.crisp.select_config --sweep-dir $S/runs --scores $S/scores/train_small.json --dest $S/sel
cat $S/sel/selection.json; ls $S/sel
# one full-size test evaluation (timing + sanity of the base model numbers)
mkdir -p $S/root_full && ln -s ../runs/crisp_a $S/root_full/crisp_a
t eval_test_full python redteam/hardening/smoke_eval.py test $S/root_full $S/scores/test_full.json $S/details/test_full 0
python3 -c "
import json; d=json.load(open('$S/scores/test_full.json'))
for e,v in d['experiments'].items():
    print(e, json.dumps(v.get('_metadata',{}).get('base_model_reference')))
    for m,r in sorted(v['results'].items()): print('  ', m, json.dumps({k: round(x,2) for k,x in r.items()}))
"
python3 -c "
import json; b=json.load(open('$S/details/test_full/_base_model.json'))
for c in b['continuations'][:6]: print(repr(c[:200]))
print('disfluency', [round(x,2) for x in b['disfluency'][:20]])
"
echo "[smoke] done"
