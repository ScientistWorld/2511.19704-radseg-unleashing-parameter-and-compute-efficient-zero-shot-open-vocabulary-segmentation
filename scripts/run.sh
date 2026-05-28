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

export MAX_IMAGES=500
export SHORTER_SIDE=448
export PREPROCESS_MODE=mmseg_rgb
export PROMPT_DENOISING_THRESH=0.5
export AMP=0

bash scripts/method.sh
