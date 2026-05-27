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

python3 eval/coco_stuff_mapping_sweep.py \
  --run-dir outputs/radseg_coco_stuff \
  --output scoring/coco_stuff_mapping_sweep.json

bash scripts/evaluate.sh outputs/radseg_coco_stuff

python3 eval/diagnose_coco_stuff.py \
  --run-dir outputs/radseg_coco_stuff \
  --output scoring/coco_stuff_diagnostics.json
