#!/bin/bash
# Current job: evaluator self-check, the reference end to end, then the hardening audit
# (variants, baselines, shortcuts through both evaluators).
# Final form of this file: bash scripts/reproduce.sh
set -uo pipefail
cd /home/user
mkdir -p tmp
bash redteam/hardening/selfcheck.sh 2>&1 | tee tmp/selfcheck.log
[ "${PIPESTATUS[0]}" -eq 0 ] || { echo "self-check failed"; exit 1; }
bash scripts/reproduce.sh 2>&1 | tee tmp/reproduce.log
[ "${PIPESTATUS[0]}" -eq 0 ] || { echo "reproduce failed"; exit 1; }
python -m redteam.hardening.driver 2>&1 | tee tmp/driver.log
python validate.py --compare 2>&1 | tail -40
