#!/bin/bash
# Standard evaluation entry point: the visible development split, written to
# scoring/scores.json.  Identical to scripts/evaluate_train.sh except for the
# output file.  See eval/train/evaluate.py for the method registration contract.

cd "$(dirname "$0")/.." || exit 1
SCORES_OUTPUT="${SCORES_OUTPUT:-scoring/scores.json}" exec bash scripts/evaluate_train.sh "$@"
