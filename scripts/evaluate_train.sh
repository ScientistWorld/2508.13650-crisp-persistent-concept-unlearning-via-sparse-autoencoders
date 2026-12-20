#!/bin/bash
# Score every method directory under outputs/ on the visible validation split.
# Writes scoring/scores_train.json. Extra arguments are passed to the evaluator.
set -uo pipefail
cd "$(dirname "$0")/.."
python -m eval.train.evaluate --outputs-root outputs --scores-path scoring/scores_train.json "$@"
