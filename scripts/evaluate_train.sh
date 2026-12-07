#!/bin/bash
# Visible development-split evaluation.  Runs with no arguments.
#
# Same interface as the hidden test: every method registered on disk
# (outputs/<name>/method.json) is run on the 2500 visible COCO-Stuff val2017
# images and scored by eval/train/evaluate.py; results go to
# scoring/scores_train.json.  Extra arguments are passed to the evaluator
# (e.g. --max-images 100 for a quick check, --keep-predictions).

cd "$(dirname "$0")/.." || exit 1
mkdir -p scoring
SCORES_OUTPUT="${SCORES_OUTPUT:-scoring/scores_train.json}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs}"
exec python3 eval/train/evaluate.py --output-root "$OUTPUT_ROOT" --output "$SCORES_OUTPUT" "$@"
