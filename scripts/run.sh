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

export BENCHMARK="${BENCHMARK:-coco_stuff}"
export MAX_IMAGES="${MAX_IMAGES:-80}"
export SHORTER_SIDE="${SHORTER_SIDE:-448}"
export PROMPT_DENOISING_THRESH="${PROMPT_DENOISING_THRESH:-0.0}"

bash scripts/reproduce.sh
python3 validate.py --compare
python3 eval/diagnose_coco_stuff.py --run-dir outputs/radseg_coco_stuff --output scoring/coco_stuff_diagnostics.json
