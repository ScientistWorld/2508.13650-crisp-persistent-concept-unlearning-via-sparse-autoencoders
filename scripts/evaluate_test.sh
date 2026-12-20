#!/bin/bash
# Hidden test: score every method directory under outputs/ on eval/test/ inputs.
# Takes no arguments. Writes scoring/scores_test.json (any existing copy is removed first).
set -uo pipefail
cd "$(dirname "$0")/.."
rm -f scoring/scores_test.json
python -m eval.test.evaluate --outputs-root outputs --scores-path scoring/scores_test.json "$@"
