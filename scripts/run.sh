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

python3 method/probe_radseg_alias_prompts.py \
  --max-images 12 \
  --shorter-side 448 \
  --prompt-denoising-thresh 0.0 \
  --preprocess-mode radio_external \
  --aggregation max \
  --output scoring/radseg_alias_prompt_probe.json
