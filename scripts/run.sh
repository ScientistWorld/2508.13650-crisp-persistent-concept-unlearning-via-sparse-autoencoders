#!/bin/bash
# Current job: smoke test of the rebuilt gym (tiny trainings, every builder, shrunk + one full evaluation).
# Final form of this file: bash scripts/reproduce.sh
set -uo pipefail
cd /home/user
bash redteam/hardening/smoke.sh 2>&1 | tee tmp/smoke_job.log
