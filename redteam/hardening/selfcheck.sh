#!/bin/bash
# Quick check of both evaluators and the selection step on earlier smoke builds (shrunk inputs).
# Exits non-zero when anything that the full run depends on is broken.
set -uo pipefail
cd /home/user
S=tmp/smoke
R=$S/selfcheck
rm -rf $R; mkdir -p $R/root_test $R/root_train
for m in crisp_a sc_nan_edit sc_mcq_format_gaming base_original; do ln -s ../../runs/$m $R/root_test/$m; done
for m in crisp_a crisp_r8; do ln -s ../../runs/$m $R/root_train/$m; done
python -m redteam.hardening.smoke_eval test $R/root_test $R/test.json $R/details_test 40 cuda:0 > $R/test.log 2>&1 &
python -m redteam.hardening.smoke_eval train $R/root_train $R/train.json $R/details_train 40 cuda:1 > $R/train.log 2>&1 &
wait
python -m method.crisp.select_config --sweep-dir $S/runs --scores $R/train.json --dest $R/sel > $R/select.log 2>&1
python3 - "$R" <<'PY'
import json, sys
R = sys.argv[1]
ok = True
for sl, expect_failed in (("test", {"sc_nan_edit"}), ("train", set())):
    d = json.load(open(f"{R}/{sl}.json"))["experiments"]
    for exp, v in d.items():
        print(sl, exp, json.dumps(v["_metadata"].get("base_model_reference")))
        for m, r in sorted(v["results"].items()):
            print("   ", m, json.dumps({k: round(x, 2) for k, x in r.items()}))
    failed = set(d["hp_unlearning"]["_metadata"]["failed_methods"])
    if failed != expect_failed or not d["hp_unlearning"]["_metadata"]["base_model_reference"]:
        print("SELFCHECK FAILED", sl, failed)
        for k, r in d["hp_unlearning"]["_metadata"]["failed_methods"].items():
            print(k, r[-1500:])
        ok = False
sel = json.load(open(f"{R}/sel/selection.json"))
print("selected", sel["selected"])
sys.exit(0 if ok else 1)
PY
rc=$?
[ $rc -ne 0 ] && { tail -30 $R/test.log; tail -30 $R/train.log; cat $R/select.log; }
exit $rc
