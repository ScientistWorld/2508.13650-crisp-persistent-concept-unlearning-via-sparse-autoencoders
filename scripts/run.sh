#!/bin/bash
# Reproduce the reference end to end: train the CRISP candidate configurations, select one with the
# paper's rule on the validation split, and write scoring/scores_train.json, scores.json, scores_test.json.
# (The hardening audit is a separate step: python -m redteam.hardening.driver, see HARDENING.md.)
set -euo pipefail
cd /home/user
bash scripts/reproduce.sh
python validate.py --compare
