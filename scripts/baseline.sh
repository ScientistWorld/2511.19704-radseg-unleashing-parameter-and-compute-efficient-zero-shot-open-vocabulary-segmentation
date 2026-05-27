#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

set -e

cd /home/user

MAX_IMAGES="${MAX_IMAGES:-40}"
BENCHMARK="${BENCHMARK:-coco_stuff}"

if [ "$BENCHMARK" = "coco_stuff" ]; then
  python3 baseline/run_constant_coco_stuff.py --max-images "$MAX_IMAGES"
  SCORES_OUTPUT=scoring/baseline_scores.json bash scripts/evaluate.sh outputs/constant_coco_stuff
elif [ "$BENCHMARK" = "coco_objects" ]; then
  python3 baseline/run_majority_coco.py --max-images "$MAX_IMAGES"
  SCORES_OUTPUT=scoring/baseline_scores.json bash scripts/evaluate.sh outputs/majority_coco_objects
else
  echo "Unknown BENCHMARK=$BENCHMARK" >&2
  exit 1
fi
