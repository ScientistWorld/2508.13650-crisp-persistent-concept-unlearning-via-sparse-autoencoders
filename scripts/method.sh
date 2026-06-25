#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."
python -m method.crisp_repro.run_crisp "$@"
