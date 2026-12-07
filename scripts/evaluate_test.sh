#!/bin/bash
# Hidden held-out test evaluation.  Runs with no arguments.
#
# Scores every method registered on disk (outputs/<name>/method.json): each
# method's predictor is run on 2500 hidden COCO-Stuff val2017 images (presented
# at the fixed input-resolution limit, shorter side 448) and its
# predictions are scored by eval/test/evaluate.py, which also fixes the class
# vocabulary, the ground truth, the test size and independently measured budgets.
# The previous scores file is deleted first; every discovered method is
# written at its worst value until it has been scored.  Needs one GPU.

cd "$(dirname "$0")/.." || exit 1
mkdir -p scoring
SCORES_OUTPUT="${SCORES_OUTPUT:-scoring/scores_test.json}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs}"
rm -f "$SCORES_OUTPUT"
exec python3 eval/test/evaluate.py --output-root "$OUTPUT_ROOT" --output "$SCORES_OUTPUT"
