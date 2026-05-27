#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

export TORCH_HOME=/home/user/data/downloads/torch
export RADIO_REPO=/home/user/method/RADIO-upstream
export SIGLIP2_MODEL_DIR=/home/user/data/downloads/siglip2-giant-opt-patch16-384
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

MAX_IMAGES="${MAX_IMAGES:-40}"
BENCHMARK="${BENCHMARK:-coco_stuff}"

if [ "$BENCHMARK" = "coco_stuff" ]; then
  python3 method/run_radseg_coco_stuff.py --max-images "$MAX_IMAGES"
  bash scripts/evaluate.sh outputs/radseg_coco_stuff
elif [ "$BENCHMARK" = "coco_objects" ]; then
  python3 method/run_radseg_coco.py --max-images "$MAX_IMAGES"
  bash scripts/evaluate.sh outputs/radseg_coco_objects
else
  echo "Unknown BENCHMARK=$BENCHMARK" >&2
  exit 1
fi
