#!/bin/bash
# Run CRISP once with the given arguments, e.g.
#   bash scripts/method.sh --output-dir outputs/my_crisp --lr 2e-5 --k 20 --lam 10
set -euo pipefail
cd "$(dirname "$0")/.."
python -m method.crisp.run_crisp "$@"
