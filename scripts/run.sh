#!/bin/bash
# TEMPORARY (redteam iteration): runs every redteam/ run in one job.
# Restored to the gym's version with `git checkout <start> -- scripts/run.sh` at the end.
set -euo pipefail
cd /home/user
bash redteam/run_all.sh
