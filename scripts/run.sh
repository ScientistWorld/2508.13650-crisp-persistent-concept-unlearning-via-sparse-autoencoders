#!/bin/bash
set -euo pipefail

cd /home/user

bash scripts/reproduce.sh
bash scripts/evaluate.sh outputs/crisp_pythia410_hp_finalcoh --score-methods crisp
bash scripts/evaluate_train.sh outputs/crisp_pythia410_hp_finalcoh
bash scripts/evaluate_test.sh outputs/crisp_pythia410_hp_finalcoh
python validate.py --compare
