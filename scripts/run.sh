#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

if [ ! -d outputs/majority_coco_objects ] || [ ! -d outputs/radseg_coco_objects ]; then
  echo "Expected completed baseline and RADSeg outputs for CPU re-evaluation." >&2
  exit 1
fi

SCORES_OUTPUT=scoring/baseline_scores.json bash scripts/evaluate.sh outputs/majority_coco_objects
bash scripts/evaluate.sh outputs/radseg_coco_objects
python3 validate.py --compare
