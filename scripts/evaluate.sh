#!/bin/bash
# Development scoring: same as evaluate_train.sh but writes scoring/scores.json.
set -uo pipefail
cd "$(dirname "$0")/.."
python -m eval.train.evaluate --outputs-root outputs --scores-path scoring/scores.json "$@"
