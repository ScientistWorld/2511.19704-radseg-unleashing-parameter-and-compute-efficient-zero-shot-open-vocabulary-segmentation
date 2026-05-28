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
export SIGLIP2_SO400M_MODEL_DIR=/home/user/data/downloads/siglip2-so400m-patch16-naflex
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

MAX_IMAGES="${MAX_IMAGES:-500}"
BENCHMARK="${BENCHMARK:-coco_stuff}"
SHORTER_SIDE="${SHORTER_SIDE:-448}"
PROMPT_DENOISING_THRESH="${PROMPT_DENOISING_THRESH:-0.5}"
PREPROCESS_MODE="${PREPROCESS_MODE:-mmseg_rgb}"
AMP="${AMP:-0}"

if [ "$BENCHMARK" = "coco_stuff" ]; then
  EXTRA_ARGS=()
  if [ "$AMP" = "1" ]; then
    EXTRA_ARGS+=(--amp)
  fi
  python3 method/run_radseg_coco_stuff.py \
    --max-images "$MAX_IMAGES" \
    --shorter-side "$SHORTER_SIDE" \
    --prompt-denoising-thresh "$PROMPT_DENOISING_THRESH" \
    --preprocess-mode "$PREPROCESS_MODE" \
    "${EXTRA_ARGS[@]}"
  bash scripts/evaluate.sh outputs/radseg_coco_stuff
elif [ "$BENCHMARK" = "coco_objects" ]; then
  python3 method/run_radseg_coco.py --max-images "$MAX_IMAGES"
  bash scripts/evaluate.sh outputs/radseg_coco_objects
else
  echo "Unknown BENCHMARK=$BENCHMARK" >&2
  exit 1
fi
